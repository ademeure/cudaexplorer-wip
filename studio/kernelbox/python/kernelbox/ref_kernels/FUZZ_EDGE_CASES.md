# CUDA Reference Kernel Fuzz Testing Status

All real-kernel ops pass both `--seeds N` (normal + seed-0 specials) and
`--fuzz N` (adversarial: NaN, inf, subnormals, 1e8, cross-product of
specials). Per-op tolerances live in `registry.py`; treat it as the source
of truth over any number in this file.

## Known issues and workarounds

### Ops with elevated fuzz_atol (pass fuzz but with relaxed tolerance)

These ops produce correct results for normal inputs (`atol` is tight) but
diverge from aten on adversarial inputs due to float32 accumulation order
differences. `fuzz_atol` is set per-op based on observed max error and is
applied **only** to whole-tensor special-value cases: the seed-0
special-value case and the `--fuzz` `fuzz_N`/`safe_N` variants.
Everything else gates at the tight base `atol`/`rtol` — normal seeds, the
`--fuzz` `rand_N` variants (pure randn, no specials), and the `--probe`
sentinel probes — matching the deployed MCP eval (`case_validators`:
`tol_seed = seed if generated.startswith("rand_") else 0`; probe
`tol_seed = seed or 1`; `_gpu_eval_entry` applies `fuzz_atol` only at
`tol_seed == 0`). The historical `fuzz_atol=1e30` "skip fuzz" tier no
longer exists — every op now carries a finite measured budget, and the
local `_verify` no longer carries the dead `atol >= 1e20`
NaN/inf-mismatch carve-out that tier once justified (NaN/inf mismatches
now fail at any tolerance, exactly like the deployed
`_verify_outputs_static`).

Ops with `fuzz_atol >= 0.1` (regenerated from `registry.py`, 2026-06-11;
the matmul family's large *absolute* budgets absorb worst-case float32
dot-product accumulation error on seed-0 inputs clamped to ~5e4):

| Op | atol | rtol | fuzz_atol | fuzz_rtol |
|---|---|---|---|---|
| mv | 0.01 | 0.01 | 16384 | 0.05 |
| mm | 0.01 | 0.01 | 8192 | 0.05 |
| addmm | 0.01 | 0.01 | 8192 | 0.05 |
| linear | 0.01 | 0.01 | 8192 | 0.05 |
| bmm | 0.01 | 0.01 | 4096 | 0.05 |
| baddbmm | 0.01 | 0.01 | 4096 | 0.05 |
| grid_sampler_2d | 0.001 | 0.01 | 16 | 0.1 |
| _cdist_forward | 0.003 | 0.01 | 4 | 0.02 |
| _fused_rms_norm_backward | 0.01 | 0.01 | 4 | 0.05 |
| cumsum | 0.001 | 0.01 | 1 | 0.1 |
| _fft_r2c | 0.1 | 0.01 | 0.25 | 0.03 |
| _log_softmax_backward_data | 0.001 | 0.01 | 0.1 | 0.1 |

Accumulation-order analysis: the "convolution" and "dot" rows of the historical table measured float32
accumulation-order divergence (errors of 60 and 16 respectively over
C_in×kH×kW / dot-product reductions with 1e8-magnitude inputs). The same
mechanism — reordered float32 reduction over large-magnitude adversarial
inputs — is what sizes the matmul-family budgets above; convolution and
dot themselves now use stabilized inputs and tight budgets (see
`registry.py` for current values).

### Implementations that match aten but are unusual

**cumprod — Sklansky parallel prefix scan:**
The kernel implements a shared-memory Sklansky scan matching PyTorch's
`tensor_kernel_scan_innermost_dim_impl` (ScanUtils.cuh). This is necessary
because the serial `acc *= x[j]` loop produces different NaN/inf patterns
than aten's parallel scan (e.g. `1.4e-45 * -1.4e-45 = -0` paired first,
then `inf * -0 = NaN`). The scan uses `block=(d1/2,)` threads each loading
2 values, which only works when d1 is a power of 2 and ≤ 2048. A serial
fallback should be added for arbitrary sizes.

**lerp — Two-formula with |w| < 0.5 boundary:**
Matches PyTorch's `ATen/native/Lerp.h` exactly. Uses `a + w*(b-a)` when
`|w| < 0.5`, `b - (1-w)*(b-a)` when `|w| >= 0.5`. Bit-identical with aten
across all 11,532 tested special×special×weight combinations. The ternary
compiles to a predicated select (no branch divergence). No single-formula
alternative matches aten — all 18 tested alternatives have 600+ mismatches.
See https://github.com/pytorch/pytorch/pull/18871 for the original discussion.

**var — Two-pass Welford algorithm:**
Replaced the numerically unstable `E[x^2] - E[x]^2` with a two-pass
approach: first compute mean in double, then `sum((x-mean)^2)/(n-1)`.
This matches aten's Welford-based implementation.

**topk — Index-based used tracking:**
The iterative top-k selection tracks used positions by index (`used[i] = j`)
instead of by value (`rv[p] == v`). This is necessary because `NaN == NaN`
is false in IEEE 754, so value-based tracking fails to mark NaN positions
as used, causing NaN to be selected repeatedly.

**native_layer_norm_backward / native_group_norm_backward — Full 3-term formula:**
Previously used simplified `grad * weight * rstd` (1 of 3 terms). Now
implements the full backward:
```
dx = (rstd/M) * (M*dy*w - sum(dy*w) - x_hat*sum(dy*w*x_hat))
```
Layer norm: two-pass per row (serial, block=(1,)).
Group norm: two-pass per (n,g) group over cpg×HW elements (serial, block=(1,)).
Both are correct but inefficient — a production kernel would use shared-memory
parallel reductions.

## Testing

```bash
# Normal inputs (tight atol/rtol) + seed-0 specials (fuzz_atol budget)
kbox batch --registry kernelbox.ref_kernels.registry --seeds 10

# Adversarial inputs — fuzz_atol budget applies to the fuzz_N/safe_N
# special-value variants; rand_N variants gate at tight atol/rtol
kbox batch --registry kernelbox.ref_kernels.registry --fuzz 10
```
