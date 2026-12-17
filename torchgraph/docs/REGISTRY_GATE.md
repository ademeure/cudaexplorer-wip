# The registry gate

The registry gate checks every CUDA reference kernel in `kernelbox.ref_kernels.registry` (also importable
as `torch_graph.cuda_ref_kernels.registry`) against eager PyTorch. It runs each op over every semantic
variant the registry declares and writes a machine-readable manifest, so the claim "the reference kernels
match aten" is a repeatable record rather than a list of past runs. The gate is `kbox batch` in registry
mode, implemented in `studio/kernelbox/python/kernelbox/batch_cli.py`, and it runs on a Linux machine with
a local CUDA GPU.

The registry also has a static audit, `torchgraph/scripts/audit_aten_variants.py`, whose report is
[ATEN_VARIANT_COVERAGE.md](ATEN_VARIANT_COVERAGE.md). The audit checks that the registry declares a
variant for every behaviour-changing schema argument, but it never runs a kernel. This gate is the
behavioural check.

## Run it

From `studio/kernelbox`, with kernelbox installed:

```bash
kbox batch --registry kernelbox.ref_kernels.registry --seeds 2 --sizes \
    --manifest manifest_fp32.json                         # the FP32 gate
kbox batch --registry kernelbox.ref_kernels.registry_f64 --seeds 2 --sizes \
    --manifest manifest_f64.json --precision f64          # the FP64 gate
```

The FP64 gate names `registry_f64` explicitly, because `--precision` changes the tolerances, the input
dtype and the output buffers, not which registry is imported. Pass `--git-sha` and `--run-timestamp` to
stamp provenance into the manifest's `meta` block. For a manifest copied from a runner that had no git
checkout or reliable clock, `studio/kernelbox/scripts/stamp_registry_manifest.py <manifest.json>` stamps
it afterwards. An unstamped manifest does not say which code it measured, so it is not a gate record.

Each op prints `PASS <name> (<cases>)` or `FAIL <name>: <first failure>`, and the exit code is non-zero
when any op fails. Registry kernels always compile IEEE, without fast math, because ATen computes that way
and the per-op tolerances were measured that way.

## What the gate executes

An op that declares `semantic_variants` (see `make_entry` in `registry_dsl.py`) runs through its hidden
task module, which `_hidden_source` in `studio/kernelbox/python/kernelbox/ref_kernels/aten_tasks.py`
generates. The module's `exact_cases` come from `_variant_exact_cases`. At the first fuzz shape, every
variant runs with seed 0 (special values such as NaN, inf and subnormals) and seed 1 (random values).
Later fuzz shapes are added only while the op has fewer than `max(128, 2 * number_of_variants)` cases, so
an op with many variants runs most of them at one shape. For each case the gate builds the inputs and
the eager reference for that variant, launches the kernel through the registry's `dispatch`, and
compares. The hidden module's `expected()` raises if no variant is active, so a case can never be graded
silently against the wrong variant. An op whose exact cases all end up skipped fails with "no exact-cases
executed" instead of passing with zero coverage.

An op without variants runs seeds `0` to `--seeds - 1`, plus `--random-seeds` fresh random seeds
(default 2) drawn anew on every run, so a kernel cannot be tuned to a fixed input set. With `--sizes`,
ops whose only resizable dimension is `n` and that have no custom output spec run again at `n` = 16, 128
and 4096. A size that an op cannot build at is logged and counted as a non-fatal skip. `--probe` (single
sentinel values injected per dimension) also runs only on ops without variants. `--fuzz N` replaces both
paths with fuzzed copies of each op's base inputs.

At `--precision f64` or `bf16`, fuzzing, probing and the extra sizes are switched off, and only the exact
cases and the seed path run. Ops whose kernel is still the placeholder copy body (`out0[i] = in0[i]`) are
reported as placeholders, not run.

## The comparator

`_verify` in `batch_cli.py` decides pass or fail. NaN positions must match exactly and infinities must
match in position and sign, at any tolerance. Magnitudes are checked as `|got - want| <= atol + rtol *
|want|` over the positions where both values are finite. The comparison runs in float64 when the
expected value is float64, and in float32 otherwise.

`_gate_tolerances` picks the budget per case. Seed 0 uses the op's loose `fuzz_atol` and `fuzz_rtol`,
because special values legitimately move results further; every other seed and every probe uses the
tight `atol` and `rtol`. Applying the fuzz budget to all seeds once left the matmul family effectively
ungated on normal inputs, so do not widen it. At `--precision bf16` both budgets have a floor of `2e-2`.
`fuzz_atol` must never be `1e20` or more: that used to be a carve-out letting NaN and inf mismatches pass,
and `extra-tests/kernelbox/test_kbox_batch_compare.py` pins its absence.

## The manifest

`--manifest PATH` writes JSON to `PATH` and the same rows as CSV beside it. The `meta` block carries
`registry`, `precision`, `git_sha`, `timestamp`, `ops`, `passed`, `failed`, `placeholders`,
`total_cases`, `elapsed_s`, `seeds` and `variants_skipped_not_applicable` (the total count). Each op row
carries `op`, `variant_count`, `cases_run`, `used_semantic_cases`, `status`, `first_fail` and
`variants_skipped_not_applicable`, a map from each skipped variant tag to its reason. That map is empty
on the FP32 gate.

## The FP64 gate

`registry_f64.OPS_F64` holds the base FP32 entries converted to double, and it validates against torch in
float64 by reusing the base inputs and references through the hidden module's precision override.
Because those inputs and references come from the base task, multi-source and parameter-heavy plans
resolve through the hidden module's `launch_context`, which the gate calls for every case. Several pieces
make the conversion honest:

- `registry_f64` exposes `OPS`, `get_kbox_state` and `dispatch` (through `batch_tail` in
  `_variant_common.py`), which is what `kbox batch --registry` needs.
- `_f64_reg` rebinds each entry's dispatch to its own f64 plan and turns float32 scalar plan parameters
  into float64, so the launcher passes 8 bytes where the kernel reads a `double`.
- `_apply_precision_to_state` in `batch_cli.py` rewrites float32 output specs to float64, so an f64 kernel
  does not write past a half-size buffer.
- `_split_f64_incompatible_variants` drops the matmul `*_out_dtype_float32` variants (of `mm`, `bmm`,
  `addmm` and `baddbmm`), because aten itself rejects float64 inputs with a float32 output. The dropped
  tags go into the entry's `skip_variants`; the gate prints a `SKIP op[tag]` line for each and records them
  in the manifest, so the skip is loud.
- A variant whose runtime context depends on the dtype (for example `nan_to_num`, whose default `posinf`
  and `neginf` are the dtype's largest values) declares a `context_by_precision` overlay, which the hidden
  module applies at f64.
- `_view_dtype_f64` handles `view.dtype` to int32, where one float64 element is two int32 words.
- `_fused_rms_norm` stays in `registry_f64._SKIP`, because its special-value cases still diverge from
  torch at f64 although finite inputs are bit-exact.

[ATEN_CORRECTNESS_NOTES.md](ATEN_CORRECTNESS_NOTES.md), section 5, explains the aten behaviours behind
these fixes. Tests that need no GPU for the skip, plan and overlay mechanics are in
`extra-tests/torchgraph/test_registry_f64_import.py` and `extra-tests/kernelbox/test_kbox_batch_compare.py`.

### FP64 tolerance policy

`OPS_F64` clones the base entries, so its `atol`, `rtol` and `fuzz_atol` budgets were measured on f32
kernels. An "f64" kernel that computes internally in f32 passes those budgets by construction, and
comparing in float64 only raises the resolution of the check without making it any stricter.

So at `--precision f64`, `_gate_tolerances` multiplies both `atol` and `rtol` by `_F64_TIGHTEN = 1e-5`,
for the seed-0 budget and the normal budget alike. A genuinely double-precision kernel's error scales by
eps64 / eps32 = 2^-52 / 2^-23, about 1.9e-9, relative to the f32-measured budget, so the tightened bar
still leaves it about four orders of magnitude of headroom. A kernel that computes in f32 overshoots the
tightened bar by about five orders. The eps ratio would support a factor near 1e-7; 1e-5 is deliberately
conservative.

An op whose f64 error genuinely does not scale with machine epsilon, for example because its algorithm
or summation order differs from aten's, declares `f64_atol` and `f64_rtol` (normal seeds) or
`f64_fuzz_atol` and `f64_fuzz_rtol` (seed 0), either on the entry or in its `validation_overrides` dict.
These are used verbatim, without scaling (`_f64_tolerance_override`). Give such an override a comment
citing the measured error, and never loosen `_F64_TIGHTEN` globally.

The policy has already caught a real mismatch. `hardsigmoid` and `hardswish` failed by about 3e-8
relative, which is the signature of f32 rounding: ATen's CUDA kernels multiply by `one_sixth = 1.0f /
6.0f`, an f32 constant widened to double, so torch's float64 result is slightly above the true `x / 6`.
Both registry kernels were rewritten to use the same constant instead of taking a tolerance escape.

## Gate pass ≠ pathology-free

The gate's verdict is the registry's `atol`/`rtol` comparison over the registry's own case set. The
numscope FP32 suite (`studio/kernelbox/scripts/aten_fp32_numscope.py`) uses the same NaN-aware
comparison, but over a broader case set (extra fuzz shapes, a power-of-two shape and the benchmark
shape), and it also classifies every output element under an IEEE-754 pathology taxonomy (`sign_error`,
`spurious_nan` and others). The two can legitimately disagree. For example, a full numscope sweep flagged
`sign_error` elements in `convolution` and `spurious_nan` elements in `scatter_reduce`, on cases the gate
never executes, while the FP32 gate passed all 241 ops.

Treat the gate as the repeatable regression check and numscope as the accuracy microscope. A green gate
does not certify that an op is free of pathologies, and a numscope finding does not mean the gate
regressed. The suite's flags are in `studio/numscope/docs/PRECISION_ANALYSIS.md`, in the section on
`aten_fp32_numscope.py`.

## What the gate does not cover

- **Most variants run at one shape.** The case cap above means a shape-dependent indexing or stride bug
  in one variant of a many-variant op can pass.
- **Ops with variants get no size fuzzing or probing.** The richest ops therefore see the least shape
  and sentinel diversity.
- **Dtype is not crossed with variants.** The FP64 gate reruns the same variants in float64; nothing
  checks each variant at each dtype as a matrix.
- **Other precision tiers are outside the gate.** `_registry_ptx` (`OPS_PTX`) and `_registry_ptx_fast`
  (`OPS_FAST`) expose the same three names as `registry_f64`, so `kbox batch --registry` can run them, but
  neither is part of the gate commands above. The bf16 tier, `_registry_ptx_bf16_safe` (`OPS_BF16`), has
  no `kbox batch` entry point; the hosted check in
  [TORCH_GRAPH_TO_KERNELBOX.md](TORCH_GRAPH_TO_KERNELBOX.md) runs its kernels on captured values.
- **Sibling overloads are asserted, not executed.** The audit classifies `out=` aliases, Python
  scalar-only, named-tensor and container-only overloads and asserts that they hide no behaviour axis,
  but no kernel runs them.
