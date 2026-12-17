# Precision Analysis Framework

> **Relocation note (RESPLIT 7.3):** moved from `torch-infinity-kernels/docs/`
> to `studio/numscope/docs/`. The sweep/report scripts it describes
> (`aten_fp32_numscope.py`, `sweep_*.py`, `error_budget.py`, ...) live in
> `studio/kernelbox/scripts/` (they drive KernelBox, and numscope never imports
> it): run the `scripts/...` commands below from `studio/kernelbox`.
> `make modal-validate-numscope-fp32` / `scripts/modal_validate_repo.py` were
> retired at 7.3 — run the scripts directly on a Linux/CUDA box with the
> canonical venv (`studio/.venv`).

Comprehensive tooling for characterizing, validating, and budgeting the numerical precision of aten ops, fused kernels, and mixed-precision computation paths.

## Architecture Overview

```
kernelbox/python/kernelbox/
  error.py        Shared error utilities (compute_errors, ULP, dtype helpers)
  probe.py        Adversarial probing (sentinel injection, dependency mapping)
  fuzz.py         Random fuzzing (special values, cross-product guarantee)

studio/kernelbox/scripts/
  sweep_error.py       Element-level GPU-vs-CPU sweep for individual aten ops
  sweep_precision.py   Statistical sweep for compound ops across dtype × variance × dim
  sweep_fusion.py      Fused vs unfused vs mixed-precision comparison
  sweep_backward.py    Backward pass gradient precision
  error_budget.py      CI-ready pass/fail checker against precision targets
  aten_fp32_numscope.py  Per-op numscope deep-dive reports: registry FP32 CUDA vs FP32 aten

Outputs:
  DEPENDENCY_MAP.md, dependency_map_compact.jsonl, dependency_map.csv
                       Input→output dependency structure for the full registry
```

---

## Module Reference

### `kernelbox/python/kernelbox/error.py`

Shared utilities used by all sweep scripts.

**`compute_errors(actual, expected) → (abs_err, rel_err)`**
- Per-element absolute and relative error as float tensors
- Preserves float64 when either input is float64; otherwise compares in float32
- Rejects mismatched shapes instead of flattening or broadcasting them silently
- NaN handling: matching NaNs → 0 error, NaN mismatch → inf error
- Relative error uses a 1e-45 floor only for an exactly-zero reference

**`error_summary(abs_err, rel_err) → dict`**
- `max_abs`, `max_rel`: worst-case errors
- `mean_abs`, `rms_abs`: average/RMS over finite absolute errors
- `p99_rel`: 99th percentile over all relative errors, including mismatches
- `n_exact`: count of zero-error agreements, including matching NaN/Inf
- `n_nan_mm`: count of nonfinite error entries (NaN or Inf mismatches)

**`ulp_error(actual, expected) → tensor`**
- Error in Units in the Last Place (ULPs)
- More meaningful than relative error near zero (where relative error inflates)
- Uses monotonic IEEE 754 ordering, with signed zeros equivalent
- Returns float64 so every possible float32 ULP distance remains exact

**`safe_cast(tensor, dtype) → tensor`**
- Casts to target dtype with range clamping for narrow types (bf16/f16/fp8)
- Prevents inf from overflow during cast (e.g., f32 value 500.0 → fp8_e4m3 max 448.0)

**`DTYPE_MAP`**: `{'f64': torch.float64, 'f32': torch.float32, 'bf16': torch.bfloat16, 'f16': torch.float16, 'fp8_e4m3': torch.float8_e4m3fn, 'fp8_e5m2': torch.float8_e5m2}`

### `kernelbox/python/kernelbox/probe.py`

Adversarial probing via sentinel injection and structural dependency mapping.

**Sentinels**: `[nan, inf, -inf, 0.0, 1.0]` — five values that each catch different classes of bugs:
| Sentinel | What it catches |
|----------|----------------|
| `nan`    | Propagation bugs: op swallows NaN, NaN leaks to wrong outputs |
| `inf`    | Overflow/saturation: inf*0 should be nan, identity value bugs |
| `-inf`   | Asymmetric handling: gelu(-inf) should be 0 not nan, max vs min identity |
| `0.0`    | Division-by-zero, log(0), normalization with zero variance |
| `1.0`    | Identity-element bugs: mul by 1 preserves, sub then add, etc. |

**Probe positions per dimension** `[0, 1, L//2, L//2+1, L-1]`:
| Position | What it catches |
|----------|----------------|
| 0        | Start boundary: off-by-one, padding, first-tile edge |
| 1        | Start+1: stride bugs, block boundary at tile_size=1 |
| L//2     | Middle: typical interior element |
| L//2+1   | Middle+1: adjacent pair detects window/tiling boundaries |
| L-1      | End boundary: last-tile edge, length-off-by-one |

**`probe_inputs(baseline_inputs)`**: Dim-slice injection. Sets entire slices to sentinels. Catches per-dim patterns: reductions, elementwise, windowed. ~25 probes per (input, dim) combination.

**`probe_elements(baseline_inputs)`**: Single-element injection at corners/center. Catches cross-dim interactions (e.g., conv2d H×W window). ~20-40 probes per float input.

**`map_dependencies(aten_fn, inputs) → dict`**: Runs all probes, classifies each (input, dim) as:
- `elementwise`: each probe affects proportional slice of output (1:1 mapping)
- `full`: every probe affects all outputs (reduction/contraction dimension)
- `local`: something in between (windowed, tiled, position-dependent)
- `none`: no output elements affected (input unused or probe can't detect)

### `kernelbox/python/kernelbox/fuzz.py`

Random fuzzing with special values and cross-product guarantee. Complements probe.py (strategic positions) with probabilistic coverage.

Three variants per seed:
- `fuzz_N`: randn + all specials (33 values including 5 NaN bit patterns, subnormals)
- `safe_N`: randn + safe specials only (no NaN/inf)
- `rand_N`: pure randn (no specials)

Cross-product guarantee: for binary ops, all 33² = 1089 combinations of special values are covered across seeds.

---

## Script Reference

### `scripts/sweep_error.py` — Element-Level Precision

Sweeps ~1800 float32 values across the full range for unary aten ops, comparing GPU vs CPU output.

```bash
python scripts/sweep_error.py                   # all transcendental ops
python scripts/sweep_error.py --op exp           # single op
python scripts/sweep_error.py --binary           # binary ops (2D grid)
python scripts/sweep_error.py --csv-dir results/ # save CSV
```

**Sweep points**: logarithmic from 1e-45 to 3.4e38 (positive + negated), unit range (-0.99 to 0.99 in 0.01 steps), special values (0, ±0, ±1, π, e, ±inf, nan).

**Output columns**: `op, input, gpu, cpu, abs_err, rel_err`

**Key findings from initial sweep**:
| Op | max_rel | Notes |
|----|---------|-------|
| Most transcendentals | ~1e-7 | Within float32 epsilon (1.19e-7) |
| gelu | 2.6e-3 | Compounded erf error near zero |
| softplus/mish/log_sigmoid | 3.5e-2 | log(1+exp(x)) precision loss near critical point |

### `scripts/sweep_precision.py` — Statistical Precision Across Dtypes

Sweeps compound ops (GELU+RMSNorm, LayerNorm, Softmax, SwiGLU) across variance × hidden_dim at various dtypes, comparing against f64 ground truth.

```bash
python scripts/sweep_precision.py rmsnorm                    # f32 vs f64
python scripts/sweep_precision.py rmsnorm --dtype bf16       # bf16 vs f64
python scripts/sweep_precision.py rmsnorm --dtype fp8_e4m3   # fp8 vs f64
python scripts/sweep_precision.py gelu_rmsnorm --all-dtypes  # compare all
python scripts/sweep_precision.py rmsnorm --device cpu       # CPU validation
python scripts/sweep_precision.py --list                     # show ops
```

**FP8 handling**: Since PyTorch ops don't support fp8 natively, inputs are quantized to fp8 then cast back to f32 before computation. This simulates the precision loss from fp8 storage while allowing the ops to run.

**Available compound ops**: `rmsnorm, gelu_rmsnorm, layernorm, softmax, gelu, silu, swiglu`

**Output columns**: `op, dtype, input_std, hidden_dim, batch, max_abs, max_rel, mean_abs, rms_abs, p99_rel, n_exact, n_total, n_nan_mm`

**Key findings**:
| Dtype | Typical RMS | Exact match % | Notes |
|-------|------------|---------------|-------|
| f32   | 5-7e-8     | ~50%          | Within float32 epsilon |
| bf16  | 3-4e-3     | 0%            | 7 mantissa bits → ~1% precision |
| f16   | 3-5e-4     | 0%            | 10 mantissa bits → ~0.1% precision |
| fp8_e4m3 | 2e-2     | 0%           | 3 mantissa bits → ~12% precision |

### `scripts/sweep_fusion.py` — Fusion Precision Analysis

Compares three accumulation strategies for fused kernels at the same working dtype, all measured against f64 ground truth:

```bash
python scripts/sweep_fusion.py gelu_rmsnorm --dtype bf16      # bf16 all modes
python scripts/sweep_fusion.py gelu_rmsnorm --all-dtypes      # all dtypes
python scripts/sweep_fusion.py attention --device cpu         # force CPU (auto fallback)
python scripts/sweep_fusion.py --list                         # show pairs
```

**Three modes**:

| Mode | Simulation | What it represents |
|------|-----------|-------------------|
| **unfused** | All computation in working dtype. Intermediate written to HBM and read back (quantization round-trip). | Chaining separate CUDA kernels: kernel1 writes bf16 to HBM, kernel2 reads bf16 from HBM. |
| **fused** | Inputs upcast to f32. All intermediates in f32 registers. Output downcast to working dtype. | Well-written fused kernel that upcasts everything to f32 in registers. Best precision, highest register pressure. |
| **mixed** | Elementwise ops in working dtype. Reductions accumulated in f32. | Realistic fused kernel: `tl.sum(x, dtype=tl.float32)` for reductions, bf16 for element ops. Best precision/cost tradeoff. |

**Key findings for GELU+RMSNorm at bf16**:
| Mode | RMS vs f64 | Precision cost |
|------|-----------|---------------|
| fused (all f32) | 2.4e-3 | Best (baseline) |
| mixed (f32 reductions) | 3.2e-3 | 33% worse than fused |
| unfused (all bf16) | 3.5e-3 | 46% worse than fused |

The mixed mode is the sweet spot: 90% of the precision benefit of full f32 upcasting, with lower register pressure and the ability to use bf16 tensor core throughput for elementwise ops.

**Available fusion pairs**: `gelu_rmsnorm, silu_rmsnorm, gelu_layernorm, swiglu`

### `scripts/sweep_backward.py` — Gradient Precision

Measures backward pass (gradient) error across dtypes. Gradients can compound error differently from forward — especially for normalization ops where the backward has a different reduction structure (mean/variance backward involves division by N and subtraction of group means).

```bash
python scripts/sweep_backward.py rmsnorm --all-dtypes
python scripts/sweep_backward.py gelu_rmsnorm --dtype bf16
python scripts/sweep_backward.py rmsnorm --device cpu
python scripts/sweep_backward.py --list
```

**Key findings**:
- f32 backward gradients are 2-10x noisier than forward (rms ~5e-7 vs ~5e-8 for rmsnorm)
- bf16 backward: rms ~3e-2 (vs ~3e-3 forward) — the backward reduction compounds bf16 quantization error
- High variance inputs (std ≥ 2.0) cause max_rel to hit 1.0 (elements near zero where gradient is O(epsilon) and f32 rounds to exactly zero)
- p99_rel is more informative than max_rel for backward (avoids near-zero outliers)

### `scripts/error_budget.py` — CI Pass/Fail Checker

Defines acceptable RMS error bounds per (op, dtype, direction) and checks against them. Exit code 1 on any violation — designed for CI pipelines.

```bash
python scripts/error_budget.py          # check all configured budgets
python scripts/error_budget.py --op rmsnorm   # single op
python scripts/error_budget.py --strict # 2x tighter bounds
python scripts/error_budget.py --device cpu   # CPU validation
```

**Current budgets** (calibrated from sweep data + safety margin):
| Direction | f32 budget | bf16 budget | Rationale |
|-----------|-----------|-------------|-----------|
| Forward   | 2e-7      | 5e-3        | ~2x float32 epsilon; ~1.5x bf16 typical |
| Backward  | 1e-6      | 5e-2        | 5-10x forward noise from gradient compounding |

Special cases: `gelu bf16 fwd` gets 8e-3 (erf approximation inflates bf16 error).

### `scripts/aten_fp32_numscope.py` — Per-Op numscope Deep-Dive Reports

The deep numerical report path over the FP32 CUDA reference registry: runs every
registry op's CUDA kernel against its FP32 PyTorch/ATen reference on Modal GPU
and emits a numscope report per op (ULP distributions, IEEE-754 pathology
taxonomy, interactive HTML) plus `index.html`, `summary.{json,csv}`, and
`cases.jsonl`. Linux/CUDA only; run it directly with the canonical venv:

```bash
# Full-registry sweep (the flag set the retired Modal numscope-fp32 suite ran):
../.venv/bin/python scripts/aten_fp32_numscope.py --seeds 0,1 --max-shapes 3 \
    --include-perf-shape --json-detail summary --profile-timing \
    --analysis-sample-numel 500000 --per-op-html fail --fail-on-error
# Focused runs:
../.venv/bin/python scripts/aten_fp32_numscope.py --ops convolution --compare-fp64-aten --depth deep
```

**Pass/fail semantics (vs the registry gate).** Each case's pass/fail is the
same NaN-aware atol/rtol comparator the registry gate uses
(`verify_nan_aware` + `resolve_case_tol` from `kernelbox.case_validators`),
always evaluated on **full tensors** — but over numscope's own, broader case
set: registry fuzz shapes plus a power-of-2 shape and (in the suite) the
perf/bench shape, with its own seed/special-profile spread. An op's `status` is
`fail` if any case breaches tolerance (NaN/inf mismatches fail at any
tolerance) or an output can't be aligned. So the registry gate
(`docs/REGISTRY_GATE.md`) and this report can legitimately disagree. For the
current worked example (gate-green vs numscope findings, incl. the specific
convolution/scatter_reduce pathologies) see `docs/REGISTRY_GATE.md` §
"Gate pass ≠ pathology-free". Treat the gate as the regression gate and this
as the accuracy microscope; neither subsumes the other.

**Flag surface** (beyond `--ops/--depth/--seeds`; argparse in `main()`):

| Flag | Values (default) | What it does |
|---|---|---|
| `--per-op-html` | `all` / `fail` / `none` (`all`; suite uses `fail`) | Which ops get the per-op deep-dive HTML. `fail` renders it only for non-pass ops — `index.html`, `summary.json/csv`, and per-op JSON still cover **every** op. HTML rendering was the dominant aggregate cost on full-registry runs (291 s of 617 s profiled). |
| `--analysis-sample-numel` | int (`1_000_000`; suite uses `500000`; `0` = unsampled) | Caps each output's concatenated per-op bundle before the analysis/report phases (which are linear in bundle size). **Mismatch-preserving sampling** (`_subsample_bundles`): ALL mismatch/non-finite positions are kept up to `cap//2` (beyond that, worst-by-\|diff\| first), the remainder is a seeded-uniform fill — so worst-ULP, pathology, and mismatch counts stay exact whenever mismatches fit in half the cap; only the bulk *matching* distribution becomes a sample. The per-case pass/fail gate is unaffected (full tensors, runs before sampling). Provenance lands in `meta["analysis_sample"]` per output + a `sampled` flag on the summary row. |
| `--json-detail` | `full` / `summary` / `none` (`full`; suite uses `summary`) | Per-op JSON artifact size: `full` is the historical LLM-facing `to_dict()` payload; `summary` is much faster on large runs; `none` skips the per-op JSON. |
| `--profile-timing` | flag (off) | Prints a `[timing] case=…` line per case (phase breakdown: inputs / fp32_reference / candidate_cuda / …) and records per-op `timing` in `summary.json` `rows[*].timing` — `phase_totals_s` (per-case phases summed) + `aggregate_s` (concatenate / analysis_sample / aggregate_compare / html / json). **This is how to profile a slow run** — don't guess at which phase dominates. |

**Shape-fuzz dim pins.** Candidate shapes (fuzzed, power-of-2, perf) are
filtered through `_satisfies_dim_specs`, which honors the registry `DimSpec`
pins (`values` / `min` / `max` / `multiple_of`) in addition to entry
`constraints`. Fuzz shapes violating an explicit pin are rejected — e.g.
`split_with_sizes`/`unbind` variants close over static sizes that must sum to
the pinned axis extent, so a doubled axis makes the aten reference itself raise
(a structural false error, not a kernel bug). numscope deliberately does not
trust the upstream fuzzer to respect pins. **Traps when you change it:** `scripts/aten_fp32_numscope.py` imports `case_validators` and `runner_and_capture` by their public names: a rename there breaks it. Its `_select_shapes` reads the frozen hidden-task `fuzz_shapes`: a dim pin there breaks the pinned `embedding_bag` selector test (check `_DEPTH_PRESETS` first). It exits 1 on per-op defects: honest output, not a harness failure; the verdict uses full tensors, before numscope sees a subsampled bundle.

**Timing budget** (full 241-op suite on Modal H100, 2026-06-12): **362 s** with
a cold NVRTC cubin cache, **~240 s projected warm** (the suite sets
`KBOX_NVRTC_DISK_CACHE` on the validation volume — see
`kernelbox/ENV_VARS.md`). History: 617 s before per-op-HTML gating, ~170 min
before analysis sampling. The `modal-validate-quick` suite is ~535 s green for
comparison.

---

## Dependency Mapping

### What it shows

For each aten op, the dependency map reveals which input elements affect which output elements, classified per dimension:

- **elementwise**: dim 0 of input → dim 0 of output, 1:1 mapping (relu, add, sigmoid)
- **full**: every element along this dim affects all outputs (sum's reduction dim, matmul's contraction dim)
- **local**: each element affects a local neighborhood (conv/pool spatial dims, cumsum)
- **none**: input doesn't affect output (comparison ops where sentinels produce same boolean result)

### How to read the CSV

```csv
op_name,input_idx,dim,dim_size,pattern,min_affected,max_affected,input_shape,output_shape
mm,0,0,64,elementwise,48,48,"(64, 32)","(3072,)"
mm,0,1,32,full,3072,3072,"(64, 32)","(3072,)"
mm,1,0,32,full,3072,3072,"(32, 48)","(3072,)"
mm,1,1,48,elementwise,64,64,"(32, 48)","(3072,)"
```

This says: for `mm(A, B)` where A is (64,32) and B is (32,48):
- A's dim 0 (rows) is elementwise → each row of A affects one row of output
- A's dim 1 (cols) is full → every column of A affects all outputs (contraction)
- B's dim 0 (rows) is full → contraction dimension
- B's dim 1 (cols) is elementwise → each column of B affects one column of output

### Sanity check flags

16 flags were found and all explained:
- **Comparison/logical ops** (eq, ne, logical_or): show "none" because sentinel values (nan, inf, 0, 1) produce the same boolean output as random values. This is a probe methodology limitation, not a bug.
- **argmax/argmin**: show "local" instead of "full" because the argmax dependency is sparse (only the max element matters, and changing one element only changes the output if it becomes the new max).

---

## Corner Cases Found

### Expanded sentinel testing: 491 findings

Testing sentinels the current probe doesn't use: `-inf`, `-0.0`, subnormals, near-max floats, binary cancellation patterns.

**Highest impact findings**:

1. **-inf is the biggest gap** (now added as 5th sentinel):
   - Activations: `gelu(-inf)`, `silu(-inf)`, `mish(-inf)` produce NaN via `inf*0` where the correct answer is 0.0 — **5 potential kernel bugs identified**
   - Normalization: softmax/layer_norm/group_norm produce NaN from all-inf input (zero variance)
   - Max ops: identity value `-1e38f` is less than `-inf` → **3 kernel bugs found and fixed** (max_pool2d, max_pool3d, topk)

2. **Near-overflow (3.4e38)**: causes accumulation overflow in sum/mean/cumsum, variance overflow in layer_norm/group_norm/batch_norm

3. **Binary cancellation** (inf-inf, inf*0): affects 95 op/sentinel pairs. Current probes test inf in isolation but never interaction patterns.

### Kernel bugs found and fixed:
| Op | Bug | Fix |
|----|-----|-----|
| amin/amax | Identity 1e38f/-1e38f too small for inf inputs | `__int_as_float(0x7f800000/0xff800000)` |
| max_pool2d/3d, topk | Same identity bug | Same fix |
| grid_sampler_2d | `(int)floorf(inf)` is undefined behavior | `isfinite()` guard |

---

## CUDA Correctness Patterns

### Key patterns for numerically correct CUDA kernels

**NaN-propagating min/max**: Use PTX `max.NaN.f32` / `min.NaN.f32` (SM 8.0+) instead of ternary comparisons. Single instruction, bit-identical, fixes signed-zero edge case.
```
Current:  (a != a || b != b ? (0.0f/0.0f) : (a > b ? a : b))  // 3-4 instructions
Better:   asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b))  // 1 instruction
```

**True infinity identity values**: Always use `__int_as_float(0x7f800000)` (+inf) and `__int_as_float(0xff800000)` (-inf) for reduction identities. Never `-1e38f` — it's less than `-inf` by definition.

**Subnormal handling (FTZ)**: NVCC defaults to `--ftz=false` (subnormals preserved). If `--use_fast_math` is used, FTZ is enabled and subnormals flush to zero. This affects only 2 ops (acosh domain, reciprocal overflow) — low priority.

**FMA (fused multiply-add)**: NVCC default `--fmad=true` matches aten behavior. Both fuse `a*b+c` into FMA. This means CUDA kernels are bit-identical to aten for linear combinations — no need to explicitly request or avoid FMA.

**Fast-math transcendentals** (`__expf`, `__logf`): These sacrifice precision for speed. For reference kernels targeting bit-identical output, always use the standard versions (`expf`, `logf`). The error characterization shows standard versions already have max_rel ~1e-7 (float32 epsilon) — there's no precision headroom to give up.

---

## Integration with kbox batch

The probe system integrates into the existing `kbox batch` CLI:

```bash
# Adversarial probing: verify CUDA kernels match aten on sentinel inputs
kbox batch -r kernelbox.ref_kernels.registry --probe

# + dependency mapping
kbox batch -r kernelbox.ref_kernels.registry --depmap

# Combined with fuzzing
kbox batch -r kernelbox.ref_kernels.registry --probe --fuzz 10

# File mode remains available for generated H5-backed kbox scripts.
# Aten reference kernels use registry mode, not committed per-op files.
kbox batch outputs/kbox/ --probe
```

The `--probe` flag generates sentinel inputs via `probe_inputs()` + `probe_elements()`, runs them through both the CUDA kernel and aten reference, and verifies they match using `_verify()` with the op's `fuzz_atol` tolerance.

**NaN/inf mismatches fail at any tolerance.** Every op has a finite measured `fuzz_atol`; there is no `atol >= 1e20` NaN carve-out (it was deleted once the regenerated registry replaced every such budget).

## Current Test Results

**Probe suite**: re-run before using as release evidence; older probe counts predate the current registry size.

**Error budgets**: thresholds are calibrated for the CUDA implementations. `--device cpu` deliberately applies the same thresholds, so backend-specific CPU numerical differences can produce real failures and should be reported, not hidden by loosening the CUDA budgets. Any NaN/Inf mismatch is an automatic budget failure even though descriptive mean/RMS metrics remain finite-only.
