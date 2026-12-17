# DeepSeek-ish FP8 / FP4 reference kernels

Four CUDA kernels in the shape of a modern low-precision decode step, with a
plan file each and a numpy CPU reference. They are written to be READ and
then OPTIMIZED: every one is correct, none is fast.

Everything is portable to sm_80 and up. The kernels were written on an L4
(sm_89), the smallest Modal GPU, and the serve builds with `nvcc -arch=sm_89 -O3 -lineinfo -cubin`. Nothing here uses
`<cuda_fp8.h>` or any sm_100-only instruction: the FP8 and FP4 buffers are
plain `const uint8_t*` and the kernels decode them with bit operations.

One command brings the whole set up:

```
examples/deepseek/demo.sh 8412      # or: make deepseek-demo
```

Against a serve that is already running:

```
python examples/deepseek/install.py --base http://127.0.0.1:8412
python examples/deepseek/install.py --base ... --only fp8_gemv
python examples/deepseek/install.py --base ... --no-build     # plans only
```

The installer builds each `.cu` as the artifact `<stem>_live` and saves one
plan per entry, with the plan template's first line (`FUNCTION = "..."`)
rewritten to that entry. It prints one line per plan and exits non-zero if
anything failed.

## The number formats

The numbers are defined once, in `src/lineinfo_split/quantref.py`. The plans
import them; the kernels re-implement the decode in a few lines of bit
operations. `tests/test_quantref.py` checks the two agree with torch.

| name | bits | values |
|---|---|---|
| bf16 | 1 sign, 8 exponent, 7 mantissa | the top half of a float32 |
| e4m3 | 1 sign, 4 exponent (bias 7), 3 mantissa | no infinity; 0x7F (+NaN) and 0xFF (-NaN) are the only NaNs; largest finite 448 |
| e2m1 | 1 sign (bit 3), 2 exponent (bias 1), 1 mantissa | magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 |
| ue8m0 | 8 bits, no sign, no mantissa | code `s` means `2**(s-127)`, so code 0 is `2**-127`; code 255 is NaN |

**Packing.** FP4 is two values per byte: the EVEN element in the LOW nibble,
the ODD element in the HIGH nibble.

### The scale rule, and why it is not the OCP MX one

One ue8m0 scale covers a run of consecutive values along a weight row: 128
values for e4m3, 32 for e2m1. The scale is `ceil(log2(amax / fmax))` over
that run, with `fmax` 448 or 6. Rounding UP means no element saturates.

OCP Microscaling (MX) picks `X = 2**(floor(log2(amax)) - emax)` instead,
where `emax` is the element format's largest exponent (8 for e4m3, 2 for
e2m1). That scale is ours, or one power of two smaller. When it is smaller,
MX also SATURATES every element that no longer fits.

We differ on purpose. MX buys one more bit on a block's small elements and
pays by CLIPPING its large ones. Rounding up gives every element the same
relative error bound and clips nothing. These kernels are judged element by
element against the host reference, and a clipped block maximum makes the
error depend on the block's extreme value — the very value that a reordered
or re-split sum moves around. The cost is about half a bit of mantissa on
average. `src/lineinfo_split/quantref.py` says the same thing next to the
code; anything that must match an MX producer bit for bit needs the MX rule,
which this module does not implement.

### What the kernels decode differently, and why it cannot matter

Each `.cu` turns a ue8m0 code into a float with one shift, `s << 23`. That
is exact for 254 of the 256 codes and wrong for two:

| code | the format | the kernels |
|---|---|---|
| 0 | `2**-127` | `0.0` |
| 255 | NaN | `+Inf` |

Neither code can arrive. A quantizer emits code 255 only for a NaN scale,
and code 0 only when a block's largest magnitude is under `fmax * 2**-127`
(2.6e-36 for e4m3, 3.5e-38 for e2m1). The plans feed finite weights near
`1/sqrt(K)`, and an all-zero block takes the fixed code 127.
`tests/test_quantref.py` pins that invariant, so the one-shift decode stays.

The e4m3 decoder has no such gap: it ORs the sign in after the NaN branch,
so code 0xFF gives -NaN, the same as the host table. The block quantizer
saturates at 448 (code 0x7E) and never emits a NaN code at all.

## The four kernels

### `fp8_gemv.cu` — FP8 weights, bf16 activations

`y[n] = sum over k of dequant(W[n][k]) * x[k]`

| buffer | type | shape |
|---|---|---|
| `x` | bf16 | `[K]` |
| `w` | e4m3 u8 | `[N][K]` row major |
| `s` | ue8m0 u8 | `[N][K/128]` |
| `y` | bf16 | `[N]` |

Entries `fp8_gemv_4096x4096`, `fp8_gemv_7168x2048`, `fp8_gemv_2048x7168`
(N x K). One warp owns one row and the 32 lanes stride over k. Grid is
`ceil(N/8)` blocks of 256 threads.

### `fp4_gemv.cu` — the same with packed FP4 weights

| buffer | type | shape |
|---|---|---|
| `x` | bf16 | `[K]` |
| `w` | e2m1 u8 | `[N][K/2]` packed |
| `s` | ue8m0 u8 | `[N][K/32]` |
| `y` | bf16 | `[N]` |

Entries `fp4_gemv_4096x4096`, `fp4_gemv_7168x2048`, `fp4_gemv_2048x7168`.
Lanes stride over the row's BYTES, so each lane does two k.

### `fp4_moe_swiglu.cu` — an FP4 SwiGLU expert block, ONE launch

`y[h] = sum over experts e of rw[e] * W_down_e . ( silu(W_gate_e . x) * (W_up_e . x) )`

H = 4096, D = 2048. The kernel does NOT route: `rw` is given.

| buffer | type | shape |
|---|---|---|
| `x` | bf16 | `[H]` |
| `w_gate`, `w_up` | e2m1 u8 | `[E][D][H/2]` |
| `s_gate`, `s_up` | ue8m0 u8 | `[E][D][H/32]` |
| `w_down` | e2m1 u8 | `[E][H][D/2]` |
| `s_down` | ue8m0 u8 | `[E][H][D/32]` |
| `rw` | f32 | `[E]` |
| `acc` | f32 | `[H]` scratch, zero on entry |
| `counter` | u32 | `[1]` scratch, zero on entry |
| `y` | bf16 | `[H]` |

Entries `fp4_moe_swiglu_e6` (E = 6) and `fp4_moe_swiglu_e2` (E = 2, the
cheap one). Grid is `E * (D/8)` blocks of 256 threads.

The plan hands the weight buffers over with their logical 3-D shape, so the
values and H5 panes show one expert at a time. A reshape moves no bytes: the
kernel reads the same row-major run either way. `acc` and `counter` are in
`expected` with an EXACT tolerance (`"tol": {"acc": {"atol": 0, "rtol": 0}}`),
because the reset writes zeros, it does not approximate them.

**Why the atomics.** The sum runs over experts AND over the D hidden rows,
and it must all happen in one launch, so no block holds a whole output
element. Each block owns one expert and 8 hidden rows, adds its part into
`acc` with float32 atomics, then takes a ticket. The block that draws the
last ticket turns `acc` into bf16, writes `y`, and zeroes `acc` and
`counter` again — so launching the kernel many times in a row (which is what
benchmarking does) stays correct. A tuned kernel may change the split; it
must keep the contract: same buffers, same layouts, scratch clean on exit.

### `fp8_multi_gemv.cu` — four GEMVs for T tokens, ONE launch

The multi-token-prediction / speculative-decode shape. Group `g` has its own
`x{g}` bf16 `[T][K]`, `w{g}` e4m3 `[N][K]`, `s{g}` ue8m0 `[N][K/128]` and
`y{g}` bf16 `[T][N]` — 16 pointer parameters in all.

Shapes (N, K): `(1536, 7168) (576, 7168) (4096, 1536) (7168, 2048)`.
Entries `fp8_multi_gemv_t1`, `fp8_multi_gemv_t4`, `fp8_multi_gemv_t8`.
One warp owns one (group, row) and holds T float32 accumulators, so the
weight row is read ONCE for all tokens. The rows of the four groups lie end
to end over the grid: 192 + 72 + 512 + 896 = 1672 blocks of 256 threads.

`x{g}` and `y{g}` are declared `[T][N]`, so the panes show them as matrices.
At T = 1 the output stays flat: a dimension of 1 is only noise.

## Sizes and the first-run cost

Real input bytes per plan, measured. Outputs and scratch are zero RECIPES:
the GPU worker regenerates them and nothing is uploaded.

| plan | inputs | `init_once()` idle | busy box | registers (sm_89) |
|---|---|---|---|---|
| `fp8_gemv_4096x4096` | 16.92 MB | 0.35 s | 2.21 s | 23 |
| `fp8_gemv_7168x2048` | 14.80 MB | 0.29 s | 0.58 s | 23 |
| `fp8_gemv_2048x7168` | 14.82 MB | 0.30 s | 0.50 s | 23 |
| `fp4_gemv_4096x4096` | 8.93 MB | 0.45 s | 0.70 s | 33 |
| `fp4_gemv_7168x2048` | 7.81 MB | 0.40 s | 0.66 s | 33 |
| `fp4_gemv_2048x7168` | 7.83 MB | 0.42 s | 0.63 s | 31 |
| `fp4_moe_swiglu_e6` | 80.23 MB | 2.23 s | 2.71 s | 37 |
| `fp4_moe_swiglu_e2` | 26.76 MB | 1.06 s | 1.18 s | 37 |
| `fp8_multi_gemv_t1` | 36.46 MB | 0.75 s | 1.57 s | 21 |
| `fp8_multi_gemv_t4` | 36.68 MB | 1.10 s | 2.46 s | 26 |
| `fp8_multi_gemv_t8` | 36.97 MB | 0.99 s | 2.17 s | 33 |

Both `init_once()` columns are real wall-clock times on the same 24-thread
box: the first on an idle box, the second while builds and a serve were
running. The plan evaluator allows 30 s, so even the busy column has more
than ten times the room it needs. `tests/test_deepseek_examples.py` fails any
plan that goes past 10 s. Registers come from
`cuobjdump --dump-resource-usage`; no kernel spills to local memory.

The MoE plan does NOT quantize its real float32 weight matrices: three
tensors of 50 million gaussians would cost several seconds. It quantizes one
modest sample for real instead — 2 million gaussians of the right size, in
blocks of 32, about 0.05 s — and then draws whole BLOCKS out of that pool,
each block's 16 packed bytes together with its ue8m0 scale. Drawing blocks
keeps the real joint distribution of codes and scales, so the dequantized
weights land within 0.5% of the standard deviation the plan asks for.

Drawing codes and scales apart does not work, and this plan used to. The
scales of gaussian blocks sit on ONE power of two — measured
`{119: 1.2%, 120: 90.4%, 121: 8.4%}` for `sigma = 1/sqrt(4096)` — while the
old shortcut spread them 50/50 over two codes and made the weights 1.65x too
big. The other three plans quantize real matrices. `_fp4_block_pool` in
`fp4_moe_swiglu.plan.py` says the same thing next to the code, and
`tests/test_deepseek_examples.py` pins the standard deviation.

**First run.** Any input at or above 1 MiB is staged on the GPU side once,
by content hash, and reused for seven days. Staging runs at roughly
3 MB/s, so the FIRST run of `fp4_moe_swiglu_e6` spends about half a minute
uploading its 80 MB of weights. Every later run of the same plan skips it.
`fp4_moe_swiglu_e2` (27 MB, about 9 s) is the cheap way in.

## Changing a shape

Two edits, and they must agree:

1. In the `.cu`: add or change the `constexpr` / template arguments, and add
   an `extern "C" __global__` entry that calls the template body with them.
   The `static_assert` lines next to `blocks_for()` state the grid.
2. In the matching `.plan.py`: add the entry to `SHAPES` with its shape.
   `grid` and `block` are computed from the same numbers.

Then re-run `install.py`. It reads the entry list out of the `.cu` text, so
nothing else needs editing.

## What a tuned kernel may change

May change: everything inside the kernel — how bytes are loaded (vector
loads, `__ldg`, shared-memory tiles, double buffering), how the reduction is
split, how many warps or blocks do the work, whether the scale is hoisted
out of the inner loop, and the grid and block shape (with the plan updated
to match).

Must NOT change: the parameter list, the buffer layouts, the block-scale
rule, the output dtype (bf16, rounded to nearest with ties to even), the
float32 accumulation, and — for the MoE — the promise that `acc` and
`counter` come back zeroed so the kernel can be launched again.
