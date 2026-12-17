# PTX Cookbook: Reductions and Compound Fused Ops

Patterns for writing correct reduction kernels and fused compound operations
targeting NVIDIA SM 9.0 (H100/Hopper) and SM 10.0 (Blackwell).

All code in this document uses `float` (f32) as the primary compute type.
bf16 inputs are upcast to f32 for accumulation (see precision notes throughout).

Reference implementations: `studio/kernelbox/python/kernelbox/ref_kernels/registry.py`
(the ATen reference registry) and fusion analysis in `studio/kernelbox/scripts/sweep_fusion.py`.

---

## 1. Warp-Level Reduction Primitives

These are the building blocks used by every reduction kernel. A warp is 32
threads executing in lockstep. Warp shuffles move register values between
lanes without touching shared memory.

### 1.1 Warp reduce-sum (f32)

CUDA intrinsic form:

```cuda
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;  // result valid in lane 0 only
}
```

Equivalent inline PTX (fully unrolled, no loop overhead):

```cuda
__device__ __forceinline__ float warp_reduce_sum_ptx(float val) {
    asm volatile(
        "{\n"
        ".reg .f32 tmp;\n"
        "shfl.sync.down.b32 tmp, %0, 16, 31, 0xffffffff;\n"
        "add.f32 %0, %0, tmp;\n"
        "shfl.sync.down.b32 tmp, %0,  8, 31, 0xffffffff;\n"
        "add.f32 %0, %0, tmp;\n"
        "shfl.sync.down.b32 tmp, %0,  4, 31, 0xffffffff;\n"
        "add.f32 %0, %0, tmp;\n"
        "shfl.sync.down.b32 tmp, %0,  2, 31, 0xffffffff;\n"
        "add.f32 %0, %0, tmp;\n"
        "shfl.sync.down.b32 tmp, %0,  1, 31, 0xffffffff;\n"
        "add.f32 %0, %0, tmp;\n"
        "}\n" : "+f"(val));
    return val;
}
```

The `shfl.sync.down.b32` instruction takes four operands after the source:
offset, clamp (31 for full warp), and mask (0xffffffff for all lanes). The
`.sync` suffix implies a warp barrier -- no separate `__syncwarp()` is needed
between consecutive shuffles.

**Cost**: 5 shuffle + 5 add instructions. Each shuffle is 1 cycle latency on
H100. Total: ~10 cycles vs ~100-150 cycles for 5 shared-memory tree reduction
steps with `__syncthreads()` barriers.

### 1.2 Warp reduce-max (f32, NaN-propagating)

For ops like `amax` that must propagate NaN (IEEE 754-2019), use `max.NaN.f32`
instead of `max.f32`. The `max.NaN.f32` PTX instruction returns NaN if either
operand is NaN. Available on SM 8.0+ (Ampere/Hopper/Blackwell).

```cuda
__device__ __forceinline__ float warp_reduce_max_nan(float val) {
    asm volatile(
        "{\n"
        ".reg .f32 tmp;\n"
        "shfl.sync.down.b32 tmp, %0, 16, 31, 0xffffffff;\n"
        "max.NaN.f32 %0, %0, tmp;\n"
        "shfl.sync.down.b32 tmp, %0,  8, 31, 0xffffffff;\n"
        "max.NaN.f32 %0, %0, tmp;\n"
        "shfl.sync.down.b32 tmp, %0,  4, 31, 0xffffffff;\n"
        "max.NaN.f32 %0, %0, tmp;\n"
        "shfl.sync.down.b32 tmp, %0,  2, 31, 0xffffffff;\n"
        "max.NaN.f32 %0, %0, tmp;\n"
        "shfl.sync.down.b32 tmp, %0,  1, 31, 0xffffffff;\n"
        "max.NaN.f32 %0, %0, tmp;\n"
        "}\n" : "+f"(val));
    return val;
}
```

The non-NaN-propagating variant uses `max.f32` (equivalent to `fmaxf`). Use
this for softmax where NaN propagation through the max step is not needed:

```cuda
__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffff, val, offset);
        val = fmaxf(val, other);
    }
    return val;
}
```

**When to use which**:
- `max.NaN.f32` (NaN-propagating): `amax`, `argmax`, `topk`, `max_pool2d`, `sort`
- `max.f32` / `fmaxf` (non-NaN-propagating): `softmax`, `log_softmax`, `SDPA`

The registry at `registry.py` documents this choice:
> We avoid fmaxf/fminf for NaN-sensitive ops because CUDA fmaxf(NaN, x) returns
> x (old IEEE 754). Ternary comparisons naturally propagate NaN since NaN
> comparisons return false.

The PTX `max.NaN.f32` replaces the 3-4 instruction ternary pattern with a
single instruction while being bit-identical on SM 8.0+.

### 1.3 Warp reduce-min (f32, NaN-propagating)

Same structure, using `min.NaN.f32`:

```cuda
__device__ __forceinline__ float warp_reduce_min_nan(float val) {
    asm volatile(
        "{\n"
        ".reg .f32 tmp;\n"
        "shfl.sync.down.b32 tmp, %0, 16, 31, 0xffffffff;\n"
        "min.NaN.f32 %0, %0, tmp;\n"
        "shfl.sync.down.b32 tmp, %0,  8, 31, 0xffffffff;\n"
        "min.NaN.f32 %0, %0, tmp;\n"
        "shfl.sync.down.b32 tmp, %0,  4, 31, 0xffffffff;\n"
        "min.NaN.f32 %0, %0, tmp;\n"
        "shfl.sync.down.b32 tmp, %0,  2, 31, 0xffffffff;\n"
        "min.NaN.f32 %0, %0, tmp;\n"
        "shfl.sync.down.b32 tmp, %0,  1, 31, 0xffffffff;\n"
        "min.NaN.f32 %0, %0, tmp;\n"
        "}\n" : "+f"(val));
    return val;
}
```

### 1.4 Warp broadcast (lane 0 to all lanes)

After a warp reduction, the result lives in lane 0. To make it available to
all 32 lanes:

```cuda
val = __shfl_sync(0xffffffff, val, 0);
```

PTX equivalent:

```cuda
asm volatile("shfl.sync.idx.b32 %0, %0, 0, 31, 0xffffffff;" : "+f"(val));
```

This is a single-cycle operation. Every reduction kernel needs this before
the per-element normalization pass (softmax divide, layernorm multiply, etc.).

### 1.5 Identity values for reduction

```cuda
// Sum/Mean identity
float val = 0.0f;

// Product identity
float val = 1.0f;

// Max identity (-infinity via bit pattern)
float val = __int_as_float(0xff800000);  // -inf

// Min identity (+infinity via bit pattern)
float val = __int_as_float(0x7f800000);  // +inf
```

The `__int_as_float` form is preferred over `(-1.0f/0.0f)` for clarity, though
both produce identical binary (NVCC evaluates `1.0f/0.0f` at compile time).

For softmax, the registry uses `-1e38f` rather than true `-inf` as the
initial max value. Both work: when all inputs are `-inf`, true `-inf` produces
`exp(-inf - (-inf)) = exp(0) = 1`, which is correct.

---

## 2. Reduction Ops (block-per-row pattern)

The registry uses a block-per-row pattern: one CUDA block (256 threads) per
output row. Each thread accumulates over `ceil(cols/256)` elements with stride
256, then a shared-memory tree reduction produces the final value.

This section shows the block-per-row pattern (as implemented in the registry)
and the warp-per-row alternative for small hidden dimensions.

### 2.1 Sum reduction

**Registry implementation** (`registry.py`):

```cuda
extern "C" __global__ void sum_reduce(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    __shared__ float sdata[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const float *ri = input + row * cols;

    // Phase 1: each thread accumulates its stripe
    float v = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) v += ri[j];

    // Phase 2: shared-memory tree reduction
    sdata[tid] = v; __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    // Phase 3: write result
    if (tid == 0) output[row] = sdata[0];
}
```

**Warp-per-row variant** (for hidden_dim <= 1024 where 32 threads suffice):

```cuda
extern "C" __global__ void sum_warp(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    unsigned int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    unsigned int lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float *ri = input + row * cols;

    float acc = 0.0f;
    for (unsigned int j = lane; j < cols; j += 32) acc += ri[j];
    acc = warp_reduce_sum(acc);

    if (lane == 0) output[row] = acc;
}
```

This packs multiple warps per block (e.g., 8 warps = 256 threads = 8 rows per
block), improving occupancy for small reductions.

**Blackwell variant with 256-bit vectorized loads** (bf16 input, f32
accumulation, 16 bf16 values per load):

```cuda
extern "C" __global__ void sum_warp_bf16_vec(
    const __nv_bfloat16 *input, float *output,
    unsigned int rows, unsigned int cols
) {
    unsigned int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    unsigned int lane = threadIdx.x % 32;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * cols;

    float acc = 0.0f;
    // Each thread loads 16 bf16 values per iteration (256 bits = 32 bytes)
    for (unsigned int j = lane * 16; j < cols; j += 32 * 16) {
        if (j + 16 <= cols) {
            // 256-bit load: 16 bf16 = 32 bytes
            uint4 v = *reinterpret_cast<const uint4*>(&ri[j]);

            // Unpack 8 bf16x2 pairs, convert to f32, accumulate
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                uint32_t lo = reinterpret_cast<uint32_t*>(&v)[k * 2];
                uint32_t hi = reinterpret_cast<uint32_t*>(&v)[k * 2 + 1];
                float a, b, c, d;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(a) : "h"((uint16_t)(lo)));
                asm("cvt.f32.bf16 %0, %1;" : "=f"(b) : "h"((uint16_t)(lo >> 16)));
                asm("cvt.f32.bf16 %0, %1;" : "=f"(c) : "h"((uint16_t)(hi)));
                asm("cvt.f32.bf16 %0, %1;" : "=f"(d) : "h"((uint16_t)(hi >> 16)));
                acc += a + b + c + d;
            }
        } else {
            // Scalar tail for non-aligned remainder
            for (unsigned int jj = j; jj < cols && jj < j + 16; jj++) {
                float tmp;
                asm("cvt.f32.bf16 %0, %1;"
                    : "=f"(tmp)
                    : "h"(*reinterpret_cast<const uint16_t*>(&ri[jj])));
                acc += tmp;
            }
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) output[row] = acc;
}
```

**Precision note**: the `cvt.f32.bf16` conversion is exact (bf16 is a subset of
f32). The f32 accumulator is critical -- accumulating in bf16 diverges as
O(sqrt(N)) for N elements. For hidden_dim=4096, bf16 accumulation produces
~64x larger relative error than f32 accumulation. See `studio/kernelbox/scripts/sweep_fusion.py`
for measured error growth.

### 2.2 Mean reduction

Same as sum, then divide by N. Two variants for the final division:

```cuda
// Exact division (IEEE-compliant, matches aten)
if (tid == 0) output[row] = sdata[0] / (float)cols;

// Fast reciprocal (2 ULP max error, for Tier 2 kernels)
float inv_n;
asm("rcp.approx.f32 %0, %1;" : "=f"(inv_n) : "f"((float)cols));
if (tid == 0) output[row] = sdata[0] * inv_n;
```

The `rcp.approx.f32` instruction computes an approximate reciprocal in a single
cycle. The maximum error is 2 ULP. For reduction results where the sum already
has O(1 ULP) accumulated rounding error, this additional 2 ULP is negligible.
But it does NOT match aten bit-identically, so use only in performance-critical
paths where relaxed tolerance is acceptable.

The registry uses exact division (`registry.py`):
```
sdata[0] / (float)cols
```

### 2.3 Max (NaN-propagating, for amax)

From `registry.py`:

```cuda
extern "C" __global__ void amax_reduce(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    __shared__ float sdata[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const float *ri = input + row * cols;

    // Identity: -infinity
    float v = __int_as_float(0xff800000);

    // Accumulate with NaN propagation
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float r = ri[j];
        v = (r != r) ? r : (r > v ? r : v);  // NaN-propagating max
    }

    // Tree reduction with NaN propagation
    sdata[tid] = v; __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float r = sdata[tid + s];
            sdata[tid] = (r != r) ? r : (r > sdata[tid] ? r : sdata[tid]);
        }
        __syncthreads();
    }
    if (tid == 0) output[row] = sdata[0];
}
```

The `(r != r) ? r : (r > v ? r : v)` ternary is 3-4 instructions. Replace
with PTX `max.NaN.f32` for a single instruction:

```cuda
    // In accumulation loop:
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float r = ri[j];
        asm("max.NaN.f32 %0, %0, %1;" : "+f"(v) : "f"(r));
    }

    // In tree reduction (or use warp_reduce_max_nan from section 1.2):
    float other = __shfl_down_sync(0xffffffff, v, offset);
    asm("max.NaN.f32 %0, %0, %1;" : "+f"(v) : "f"(other));
```

### 2.4 Min (NaN-propagating, for amin)

Same pattern as max, using `min.NaN.f32` and identity `+inf`:

```cuda
    float v = __int_as_float(0x7f800000);  // +inf

    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float r = ri[j];
        asm("min.NaN.f32 %0, %0, %1;" : "+f"(v) : "f"(r));
    }
```

---

## 3. Softmax (block-per-row, 3-pass)

The canonical softmax implementation from `registry.py`. Three passes over the data:

1. **Max reduction** (numerical stability)
2. **Exp + sum reduction** (compute exp(x - max) and sum)
3. **Normalize** (divide each element by sum)

### 3.1 Three-pass softmax (registry implementation)

```cuda
extern "C" __global__ void softmax_3pass(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    __shared__ float sdata[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;

    // Pass 1: max reduction (NON-NaN-propagating -- use fmaxf)
    float v = -1e38f;
    for (unsigned int j = tid; j < cols; j += blockDim.x)
        v = fmaxf(v, ri[j]);
    sdata[tid] = v; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid+s]);
        __syncthreads();
    }
    float row_max = sdata[0];

    // Pass 2: exp(x - max) + sum reduction
    float lsum = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float e = expf(ri[j] - row_max);
        ro[j] = e;      // store exp values for pass 3
        lsum += e;
    }
    sdata[tid] = lsum; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid+s];
        __syncthreads();
    }

    // Pass 3: normalize
    float inv = 1.0f / sdata[0];
    for (unsigned int j = tid; j < cols; j += blockDim.x)
        ro[j] *= inv;
}
```

**Why fmaxf and not max.NaN.f32 in softmax**: Softmax does NOT need NaN
propagation in the max step. If any input is NaN:
- `fmaxf(NaN, x) = x`, so `row_max` is finite
- `expf(NaN - row_max) = NaN`, so `lsum` includes NaN
- `1.0f / NaN = NaN`, and `NaN * inv = NaN`
- All outputs become NaN through the exp/div path

Using `max.NaN.f32` would produce the same final result (all NaN) but is slower
than `fmaxf` (which is a single hardware instruction). The registry
intentionally uses `fmaxf` here.

### 3.2 Online softmax (2-pass, warp-per-row)

The online algorithm tracks running max and sum simultaneously in a single pass,
reducing memory traffic from 3 loads to 2:

```cuda
__device__ __forceinline__ void warp_online_softmax(
    float &m,   // running max
    float &d    // running denominator (sum of exp)
) {
    // After per-thread accumulation, combine across warp
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_m = __shfl_down_sync(0xffffffff, m, offset);
        float other_d = __shfl_down_sync(0xffffffff, d, offset);
        float new_m = fmaxf(m, other_m);
        d = d * expf(m - new_m) + other_d * expf(other_m - new_m);
        m = new_m;
    }
}

extern "C" __global__ void softmax_online(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    unsigned int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    unsigned int lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;

    // Pass 1: online max + sum (single pass over data)
    float m = -INFINITY, d = 0.0f;
    for (unsigned int j = lane; j < cols; j += 32) {
        float x = ri[j];
        float m_new = fmaxf(m, x);
        d = d * expf(m - m_new) + expf(x - m_new);
        m = m_new;
    }

    // Warp-level online reduction
    warp_online_softmax(m, d);
    m = __shfl_sync(0xffffffff, m, 0);
    d = __shfl_sync(0xffffffff, d, 0);

    // Pass 2: normalize
    float inv_d = 1.0f / d;
    for (unsigned int j = lane; j < cols; j += 32)
        ro[j] = expf(ri[j] - m) * inv_d;
}
```

The online approach reduces global memory loads from 3N to 2N (each element
loaded once in pass 1 for max+sum, once in pass 2 for normalize). The cost is
extra `expf` calls during the warp reduction (5 extra `expf` per thread for the
5 shuffle steps), but this is register-only computation.

**Numerical property**: `expf(m - m_new)` is always <= 1.0 (since `m_new >=
m`), so there is no overflow risk. When `m == m_new`, `expf(0) = 1.0` exactly.

### 3.3 Blackwell variant (256-bit vectorized loads, warp-per-row)

```cuda
extern "C" __global__ void softmax_blackwell(
    const __nv_bfloat16 *input, __nv_bfloat16 *output,
    unsigned int rows, unsigned int cols
) {
    unsigned int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    unsigned int lane = threadIdx.x % 32;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * cols;
    __nv_bfloat16 *ro = output + row * cols;

    // Pass 1: vectorized max (256-bit loads, 16 bf16 per load)
    float m = -INFINITY;
    for (unsigned int j = lane * 16; j < cols; j += 32 * 16) {
        if (j + 16 <= cols) {
            uint4 v = *reinterpret_cast<const uint4*>(&ri[j]);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                uint16_t raw = reinterpret_cast<uint16_t*>(&v)[k];
                float fv;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(fv) : "h"(raw));
                m = fmaxf(m, fv);
            }
            // second half of uint4
            #pragma unroll
            for (int k = 8; k < 16; k++) {
                uint16_t raw = reinterpret_cast<uint16_t*>(&v)[k];
                float fv;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(fv) : "h"(raw));
                m = fmaxf(m, fv);
            }
        }
    }
    m = warp_reduce_max(m);
    m = __shfl_sync(0xffffffff, m, 0);

    // Pass 2: vectorized exp + sum
    float denom = 0.0f;
    for (unsigned int j = lane * 16; j < cols; j += 32 * 16) {
        if (j + 16 <= cols) {
            uint4 v = *reinterpret_cast<const uint4*>(&ri[j]);
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                uint16_t raw = reinterpret_cast<uint16_t*>(&v)[k];
                float fv;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(fv) : "h"(raw));
                denom += expf(fv - m);
            }
        }
    }
    denom = warp_reduce_sum(denom);
    denom = __shfl_sync(0xffffffff, denom, 0);
    float inv_denom = 1.0f / denom;

    // Pass 3: normalize and convert back to bf16
    for (unsigned int j = lane * 16; j < cols; j += 32 * 16) {
        if (j + 16 <= cols) {
            uint4 v = *reinterpret_cast<const uint4*>(&ri[j]);
            uint4 out_v;
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                uint16_t raw = reinterpret_cast<uint16_t*>(&v)[k];
                float fv;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(fv) : "h"(raw));
                float result = expf(fv - m) * inv_denom;
                uint16_t out_raw;
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out_raw) : "f"(result));
                reinterpret_cast<uint16_t*>(&out_v)[k] = out_raw;
            }
            *reinterpret_cast<uint4*>(&ro[j]) = out_v;
        }
    }
}
```

The Blackwell variant loads 32 bytes per thread per iteration (16 bf16 values),
achieving 256-bit memory transactions. All arithmetic is in f32. The
`cvt.rn.bf16.f32` instruction converts back to bf16 with round-to-nearest-even.

---

## 4. RMSNorm (warp-per-row)

RMSNorm (Root Mean Square Layer Normalization):

```
rms = rsqrt(mean(x^2) + eps)
output = x * rms * weight
```

Two passes: (1) compute mean of x^2, (2) normalize.

### 4.1 Basic f32 implementation

```cuda
extern "C" __global__ void rmsnorm(
    const float *input, const float *weight, float *output,
    unsigned int rows, unsigned int cols, float eps
) {
    unsigned int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    unsigned int lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;

    // Pass 1: sum of squares (f32 accumulation)
    float ss = 0.0f;
    for (unsigned int j = lane; j < cols; j += 32) {
        float v = ri[j];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    ss = __shfl_sync(0xffffffff, ss, 0);

    // Compute rstd
    float rstd = rsqrtf(ss / (float)cols + eps);

    // Pass 2: normalize
    for (unsigned int j = lane; j < cols; j += 32)
        ro[j] = ri[j] * rstd * weight[j];
}
```

`rsqrtf` is a hardware instruction on NVIDIA GPUs (single cycle, 2 ULP max
error). This precision is sufficient for normalization. The registry uses
`rsqrtf` throughout layer_norm, group_norm, and SDPA kernels.

### 4.2 Fused single-pass variant (register-buffered)

If the hidden dimension fits in registers (e.g., 32 elements per thread for
hidden_dim=1024), load once and compute both passes from registers:

```cuda
extern "C" __global__ void rmsnorm_fused(
    const float *input, const float *weight, float *output,
    unsigned int rows, unsigned int cols, float eps
) {
    unsigned int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    unsigned int lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;

    // Load into registers (assumes cols/32 values per thread)
    // For hidden_dim=1024: 32 f32 values = 128 bytes per thread
    float vals[32];  // adjust size to cols/32
    unsigned int n_per_thread = (cols + 31) / 32;

    float ss = 0.0f;
    for (unsigned int k = 0; k < n_per_thread; k++) {
        unsigned int j = lane + k * 32;
        if (j < cols) {
            vals[k] = ri[j];
            ss += vals[k] * vals[k];
        }
    }
    ss = warp_reduce_sum(ss);
    ss = __shfl_sync(0xffffffff, ss, 0);
    float rstd = rsqrtf(ss / (float)cols + eps);

    // Normalize from registers (no second global memory load)
    for (unsigned int k = 0; k < n_per_thread; k++) {
        unsigned int j = lane + k * 32;
        if (j < cols) ro[j] = vals[k] * rstd * weight[j];
    }
}
```

This halves global memory reads (one load instead of two) at the cost of
register pressure. For hidden_dim=1024 with 32 values per thread, this uses
128 bytes = 32 registers per thread, well within H100's 255-register limit.

### 4.3 Blackwell bf16 variant

```cuda
extern "C" __global__ void rmsnorm_bf16(
    const __nv_bfloat16 *input, const __nv_bfloat16 *weight,
    __nv_bfloat16 *output,
    unsigned int rows, unsigned int cols, float eps
) {
    unsigned int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    unsigned int lane = threadIdx.x % 32;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * cols;
    __nv_bfloat16 *ro = output + row * cols;

    // Pass 1: sum of squares with 256-bit loads, f32 accumulation
    float ss = 0.0f;
    for (unsigned int j = lane * 16; j < cols; j += 32 * 16) {
        if (j + 16 <= cols) {
            uint4 v = *reinterpret_cast<const uint4*>(&ri[j]);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                uint32_t lo = reinterpret_cast<uint32_t*>(&v)[k * 2];
                uint32_t hi = reinterpret_cast<uint32_t*>(&v)[k * 2 + 1];
                float a, b, c, d;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(a) : "h"((uint16_t)(lo)));
                asm("cvt.f32.bf16 %0, %1;" : "=f"(b) : "h"((uint16_t)(lo >> 16)));
                asm("cvt.f32.bf16 %0, %1;" : "=f"(c) : "h"((uint16_t)(hi)));
                asm("cvt.f32.bf16 %0, %1;" : "=f"(d) : "h"((uint16_t)(hi >> 16)));
                ss += a*a + b*b + c*c + d*d;
            }
        }
    }
    ss = warp_reduce_sum(ss);
    ss = __shfl_sync(0xffffffff, ss, 0);
    float rstd = rsqrtf(ss / (float)cols + eps);

    // Pass 2: normalize with vectorized load/store
    for (unsigned int j = lane * 16; j < cols; j += 32 * 16) {
        if (j + 16 <= cols) {
            uint4 v_in = *reinterpret_cast<const uint4*>(&ri[j]);
            // Weight may have different base -- load separately
            uint4 v_w = *reinterpret_cast<const uint4*>(&weight[j]);
            uint4 v_out;
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                float fv, fw;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(fv)
                    : "h"(reinterpret_cast<uint16_t*>(&v_in)[k]));
                asm("cvt.f32.bf16 %0, %1;" : "=f"(fw)
                    : "h"(reinterpret_cast<uint16_t*>(&v_w)[k]));
                float result = fv * rstd * fw;
                uint16_t out_raw;
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out_raw) : "f"(result));
                reinterpret_cast<uint16_t*>(&v_out)[k] = out_raw;
            }
            *reinterpret_cast<uint4*>(&ro[j]) = v_out;
        }
    }
}
```

---

## 5. LayerNorm (block-per-row)

LayerNorm (Layer Normalization):

```
mean = mean(x)
var = mean((x - mean)^2)
output = (x - mean) * rsqrt(var + eps) * weight + bias
```

### 5.1 Two-sum variance (registry implementation)

From `registry.py`:

```cuda
extern "C" __global__ void layer_norm(
    const float *input, const float *weight, const float *bias,
    float *output, unsigned int rows, unsigned int cols, float eps
) {
    __shared__ float s_sum[256], s_sq[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;

    // Pass 1: compute sum(x) and sum(x^2) simultaneously
    float ls = 0.0f, lsq = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float v = ri[j];
        ls += v;
        lsq += v * v;
    }

    // Tree reduction for both sums
    s_sum[tid] = ls; s_sq[tid] = lsq; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid+s];
            s_sq[tid] += s_sq[tid+s];
        }
        __syncthreads();
    }

    // Compute mean and rstd
    float mean = s_sum[0] / (float)cols;
    float rstd = rsqrtf(s_sq[0] / (float)cols - mean * mean + eps);

    // Pass 2: normalize
    for (unsigned int j = tid; j < cols; j += blockDim.x)
        ro[j] = (ri[j] - mean) * rstd * weight[j] + bias[j];
}
```

**Variance computation**: Uses `var = E[x^2] - E[x]^2`. This is numerically
unstable when the mean is large relative to the variance (catastrophic
cancellation in the subtraction). For float32 inputs with typical neural network
activations (mean near 0, std near 1), this is acceptable.

For exact variance computation, use Welford's algorithm or the two-pass method
(compute mean first, then compute variance in a second pass). The registry's
`var` kernel (`registry.py`) uses a true two-pass Welford approach
with double-precision accumulation.

### 5.2 Welford's algorithm (numerically stable, single shared-memory pass)

```cuda
extern "C" __global__ void layer_norm_welford(
    const float *input, const float *weight, const float *bias,
    float *output, unsigned int rows, unsigned int cols, float eps
) {
    __shared__ float s_mean[256], s_m2[256], s_count[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;

    // Pass 1: Welford online mean + variance
    float w_mean = 0.0f, w_m2 = 0.0f;
    float w_count = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        w_count += 1.0f;
        float delta = ri[j] - w_mean;
        w_mean += delta / w_count;
        w_m2 += delta * (ri[j] - w_mean);
    }

    // Parallel Welford merge in shared memory
    s_mean[tid] = w_mean;
    s_m2[tid] = w_m2;
    s_count[tid] = w_count;
    __syncthreads();

    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            float c_a = s_count[tid], c_b = s_count[tid+s];
            float c_ab = c_a + c_b;
            if (c_ab > 0.0f) {
                float delta = s_mean[tid+s] - s_mean[tid];
                s_mean[tid] = (c_a * s_mean[tid] + c_b * s_mean[tid+s]) / c_ab;
                s_m2[tid] += s_m2[tid+s] + delta * delta * c_a * c_b / c_ab;
                s_count[tid] = c_ab;
            }
        }
        __syncthreads();
    }

    float mean = s_mean[0];
    float rstd = rsqrtf(s_m2[0] / (float)cols + eps);

    // Pass 2: normalize
    for (unsigned int j = tid; j < cols; j += blockDim.x)
        ro[j] = (ri[j] - mean) * rstd * weight[j] + bias[j];
}
```

Welford's requires 3 shared memory arrays instead of 2 (an extra 1KB for 256
threads), but avoids catastrophic cancellation. For bf16 inputs where
`E[x^2] - E[x]^2` is particularly dangerous (bf16 has only 7 bits of mantissa),
Welford's is strongly preferred.

### 5.3 Precision comparison: two-sum vs Welford

The two-sum method (`E[x^2] - E[x]^2`) fails when:
- `E[x]` is large (e.g., bias-shifted activations)
- `var(x)` is small relative to `E[x]^2`

Example: `x ~ N(100, 0.01)` with hidden_dim=4096 in f32:
- `E[x^2] ~ 10000.0001`, `E[x]^2 ~ 10000.0`
- The subtraction loses ~8 decimal digits of precision
- `eps` (1e-5) saves you from negative variance but not from wrong variance

The `var` kernel in the registry (`registry.py`) handles this
correctly by using double-precision accumulation AND two-pass Welford:

```cuda
// First pass: compute mean in double
__shared__ double s_sum[256];
double ls = 0.0;
for (...) ls += (double)ri[j];
double mean = s_sum[0] / (double)cols;

// Second pass: compute variance around exact mean
double lsq = 0.0;
for (...) { double d = (double)ri[j] - mean; lsq += d*d; }
```

### 5.4 Double vs float accumulation in normalization

The registry is inconsistent here:

| Kernel | Accumulation | Rationale |
|--------|-------------|-----------|
| `native_layer_norm` | float | Typical hidden dims (256-4096), aten uses float |
| `var` | double | Adversarial inputs, `fuzz_atol=1e8` |
| `native_group_norm` | double | Large group sizes, `fuzz_atol=1e30` |
| `native_batch_norm` | double (normalize only) | Elementwise, no reduction in kernel |

For production kernels matching aten: use float accumulation for layer_norm.
For kernels that must handle adversarial inputs: use double. The shared memory
cost of double (2x) is negligible on H100 (228KB shared memory).

---

## 6. Compound Fused Ops

Fusion eliminates memory round-trips between ops. When two ops run as separate
kernels, the intermediate result is written to global memory in the working
dtype and read back. Fusion keeps intermediates in registers (f32).

`studio/kernelbox/scripts/sweep_fusion.py` measures the precision impact: unfused (memory
round-trip in working dtype), fused (all f32 registers), and mixed (elementwise
in working dtype, reductions in f32). The mixed mode matches what realistic
fused kernels do.

### 6.1 GELU + RMSNorm

The canonical fusion example from `sweep_fusion.py`. Three separate
operations become one kernel:

```
h = gelu(x)                          // elementwise
rms = rsqrt(mean(h^2) + eps)         // reduction
out = h * rms * weight                // elementwise
```

**Unfused** (two separate kernels):
```
Kernel 1: h = gelu(x)                // read x from GMEM, write h to GMEM
Kernel 2: out = rmsnorm(h, weight)   // read h from GMEM, write out to GMEM
```
Total GMEM traffic: 2 reads + 2 writes of the full tensor (4N elements).

**Fused** (one kernel):
```
Kernel: read x -> compute gelu in registers -> reduce h^2 -> broadcast rms
        -> multiply by weight -> write out
```
Total GMEM traffic: 1 read + 1 write (2N elements).

#### Fused kernel implementation:

```cuda
extern "C" __global__ void gelu_rmsnorm_fused(
    const float *input, const float *weight, float *output,
    unsigned int rows, unsigned int cols, float eps
) {
    unsigned int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    unsigned int lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;

    // Single pass: compute gelu, accumulate h^2
    float ss = 0.0f;
    unsigned int n_per_thread = (cols + 31) / 32;

    // Buffer gelu outputs in registers (for hidden_dim <= 1024)
    float h_buf[32];
    for (unsigned int k = 0; k < n_per_thread; k++) {
        unsigned int j = lane + k * 32;
        if (j < cols) {
            float x = ri[j];
            // GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
            float h = (isinf(x) ? (x > 0.0f ? x : 0.0f)
                       : x * 0.5f * (1.0f + erff(x * 0.7071067811865476f)));
            h_buf[k] = h;
            ss += h * h;
        }
    }

    // Warp reduction for sum of squares
    ss = warp_reduce_sum(ss);
    ss = __shfl_sync(0xffffffff, ss, 0);

    // RMS normalization
    float rstd = rsqrtf(ss / (float)cols + eps);

    // Write normalized output
    for (unsigned int k = 0; k < n_per_thread; k++) {
        unsigned int j = lane + k * 32;
        if (j < cols)
            ro[j] = h_buf[k] * rstd * weight[j];
    }
}
```

The key insight: gelu output stays in registers (`h_buf`), never written to
global memory. The reduction over `h^2` accumulates in f32 regardless of the
input dtype. This is the "mixed" precision mode from `sweep_fusion.py`:
elementwise in working dtype, reduction in f32.

#### Blackwell bf16 variant:

```cuda
extern "C" __global__ void gelu_rmsnorm_bf16(
    const __nv_bfloat16 *input, const __nv_bfloat16 *weight,
    __nv_bfloat16 *output,
    unsigned int rows, unsigned int cols, float eps
) {
    unsigned int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    unsigned int lane = threadIdx.x % 32;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * cols;
    __nv_bfloat16 *ro = output + row * cols;

    // 256-bit vectorized: 16 bf16 per load
    float ss = 0.0f;
    // Store gelu outputs for reuse (f32 to avoid double conversion)
    float h_vals[512];  // max hidden_dim / 32 * 16
    unsigned int h_idx = 0;

    for (unsigned int j = lane * 16; j < cols; j += 32 * 16) {
        if (j + 16 <= cols) {
            uint4 v = *reinterpret_cast<const uint4*>(&ri[j]);
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                float x;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(x)
                    : "h"(reinterpret_cast<uint16_t*>(&v)[k]));
                // GELU in f32
                float h = (isinf(x) ? (x > 0.0f ? x : 0.0f)
                           : x * 0.5f * (1.0f + erff(x * 0.7071067811865476f)));
                h_vals[h_idx++] = h;
                ss += h * h;
            }
        }
    }

    ss = warp_reduce_sum(ss);
    ss = __shfl_sync(0xffffffff, ss, 0);
    float rstd = rsqrtf(ss / (float)cols + eps);

    // Write back with vectorized store
    h_idx = 0;
    for (unsigned int j = lane * 16; j < cols; j += 32 * 16) {
        if (j + 16 <= cols) {
            uint4 v_w = *reinterpret_cast<const uint4*>(&weight[j]);
            uint4 v_out;
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                float fw;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(fw)
                    : "h"(reinterpret_cast<uint16_t*>(&v_w)[k]));
                float result = h_vals[h_idx++] * rstd * fw;
                uint16_t out_raw;
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out_raw) : "f"(result));
                reinterpret_cast<uint16_t*>(&v_out)[k] = out_raw;
            }
            *reinterpret_cast<uint4*>(&ro[j]) = v_out;
        }
    }
}
```

### 6.2 Residual + LayerNorm

```
h = x + residual           // elementwise
out = layernorm(h, w, b)   // reduction + elementwise
```

This is common in transformer blocks (post-attention and post-FFN residual
connections). Without fusion, the residual sum writes to global memory, then
layer_norm reads it back.

```cuda
extern "C" __global__ void residual_layernorm_fused(
    const float *x, const float *residual,
    const float *weight, const float *bias,
    float *output,
    unsigned int rows, unsigned int cols, float eps
) {
    __shared__ float s_sum[256], s_sq[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const float *rx = x + row * cols;
    const float *rr = residual + row * cols;
    float *ro = output + row * cols;

    // Pass 1: compute h = x + residual, accumulate sum(h) and sum(h^2)
    float ls = 0.0f, lsq = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float h = rx[j] + rr[j];
        ro[j] = h;       // store h for pass 2 (or use registers if fits)
        ls += h;
        lsq += h * h;
    }

    s_sum[tid] = ls; s_sq[tid] = lsq; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid+s];
            s_sq[tid] += s_sq[tid+s];
        }
        __syncthreads();
    }

    float mean = s_sum[0] / (float)cols;
    float rstd = rsqrtf(s_sq[0] / (float)cols - mean * mean + eps);

    // Pass 2: normalize (re-read h from output buffer)
    for (unsigned int j = tid; j < cols; j += blockDim.x)
        ro[j] = (ro[j] - mean) * rstd * weight[j] + bias[j];
}
```

This kernel reads `x` and `residual` once each and writes `output` once
(with a read-back in pass 2 from the output buffer). Total GMEM: 3 reads + 1
write vs 4 reads + 2 writes unfused.

For the register-buffered variant (hidden_dim small enough to fit in registers),
the output buffer read-back in pass 2 is eliminated entirely.

### 6.3 Fusion barrier rules

A graph-level fusion engine that generates CUDA from ATen ops classifies them as:

- **Fusable**: elementwise ops (unary, binary, ternary): 40+ ops including all
  activations, math and comparisons
- **Barriers** (break the fusion chain):
  - Reductions (`sum`, `mean`, `softmax`, `layer_norm`, etc.)
  - Layout-changing ops (`view`, `transpose`, `permute`, `reshape`)
  - Non-CUDA ops (`mm`, `bmm`, `addmm`, `embedding`, `convolution`)

A fused region is a maximal chain of elementwise ops on same-shaped data between
barriers. When a reduction appears mid-chain, it splits the elementwise
sequence into pre-reduction and post-reduction groups, which can potentially be
fused into the reduction kernel itself (as in GELU+RMSNorm above).

---

## Precision Notes

These apply to all kernels in this document.

### Reduction accumulation must be f32

Reductions MUST accumulate in f32 even for bf16 inputs. bf16 has a 7-bit
mantissa (vs f32's 23-bit), so accumulating N values in bf16 loses precision
as O(sqrt(N)). For hidden_dim=4096, bf16 accumulation produces ~64x larger
relative error than f32 accumulation.

The f32 accumulator is the single most critical precision decision in any
reduction kernel. This applies to: sum, mean, variance, softmax denominator,
RMSNorm sum-of-squares, and LayerNorm mean/variance.

From `studio/kernelbox/scripts/sweep_fusion.py`, the "mixed" precision mode (elementwise
in working dtype, reductions in f32) matches what production kernels do:
```python
def _mixed_gelu_rmsnorm(x, w, eps=1e-5):
    h = torch.nn.functional.gelu(x)               # bf16 elementwise
    rms = h.float().pow(2).mean(-1, keepdim=True)  # f32 accumulation
    rms = rms.add(eps).rsqrt()
    return (h * rms.to(x.dtype) * w).to(x.dtype)
```

### rsqrt precision

`rsqrtf` (PTX: `rsqrt.approx.f32`) has 2 ULP max error. This is sufficient
for normalization: the relative error in the final output is dominated by the
accumulated rounding in the reduction, not the 2 ULP from rsqrt. The registry
uses `rsqrtf` for all normalization ops with `atol=1e-4`.

For higher precision, use Newton-Raphson refinement:
```cuda
float y = rsqrtf(x);                     // ~2 ULP
y = y * (1.5f - 0.5f * x * y * y);      // ~0.5 ULP after one iteration
```
This is rarely needed in practice.

### Softmax max: non-NaN-propagating is correct

Softmax uses `fmaxf` (PTX: `max.f32`) for the row-max step, not
`max.NaN.f32`. This is intentional and correct. If any input is NaN, the NaN
propagates through `expf(NaN - row_max) = NaN` regardless of what `row_max` is.
The `fmaxf` path is faster (single instruction vs ternary) and produces
identical results.

### Compile-time constants

NVCC evaluates these at compile time (no runtime cost):
- `0.0f/0.0f` produces NaN constant `0x7FC00000`
- `1.0f/0.0f` produces +inf constant `0x7F800000`
- `__int_as_float(0xff800000)` produces -inf (type pun, no instruction)

### FMA behavior

NVCC fuses `a * b + c` into FMA by default (`--fmad=true`). FMA has a single
rounding step instead of two, producing more precise results. Both the registry
kernels and aten use FMA, so results match. The only kernel with explicit FMA
(`__fmaf_rn`) is `lerp`, where the specific rounding behavior is essential for
bit-identical results.

For the normalization final step `(x - mean) * rstd * weight + bias`, NVCC
will compile this as `fma(rstd * weight, x - mean, bias)` or similar. The exact
fusion pattern depends on the compiler and may differ from aten, which is why
`native_layer_norm` has `atol=1e-4` rather than exact match.

### Subnormal handling

All kernels compile with `--ftz=false` (NVCC default), preserving subnormal
float32 values. Using `--use_fast_math` would enable FTZ and break aten
compatibility. The registry's SPECIAL test values include subnormals (`1e-45`,
which is below `FLT_MIN ~ 1.18e-38`).
