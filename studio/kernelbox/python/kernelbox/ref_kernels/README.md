# Aten CUDA Reference Registry

This directory contains the authoritative KernelBox-format CUDA reference
registry for Core Aten IR ops.

The source of truth is `registry.py` (which aggregates `_ops_elementwise.py`,
`_ops_nn.py`, and `_ops_extra.py` over `_registry_core.py`), backed by
`registry_dsl.py` and shared helpers. The old standalone per-op `aten_*.py` files and their
generator were removed because they drifted from the registry. Do not
reintroduce that second source of truth.

## Where the kernels and plans live

The registry modules define each entry in Python, but the CUDA text and the
static plan tables they use are files beside them, read by `_assets.py`:

- `kernels/<tier>/<name>.cu` holds one CUDA source, read with
  `load_kernel("<tier>", "<name>")`. The tiers follow the modules: `base`
  (`registry.py`), `ptx`, `fast` and `bf16` (the three variants below).
- `plans/<tier>.json` holds the static launch plans and shape tables of
  `registry.py` (`base`) and `_registry_ptx_bf16_safe.py` (`bf16`). Each module
  reads its file once with `load_plan_table("<tier>")` and takes a plan with
  `.plan("<name>")` (a fresh deep copy each call) and a shape table with
  `.shapes("<name>")`.

Python still composes what several kernels share, so each piece of CUDA has
one file. A fragment such as `bf16/warp_reduce_macros.cu`,
`bf16/reduce_helpers.cu`, `fast/reduce_macros.cu` or `base/div_floor_helper.cu`
is prepended in Python to the kernels that use it, a template such as
`bf16/scan_template.cu` is specialized with `.replace`, and a value the launch
code also uses (`_MAX_ELEMS_SMX`, `MM_TILE_*`) is formatted into the kernel in
Python. Kernels that a Python function generates per op (`_vec_row_reduce`,
`_emit_mm_like`, `_row_reduce_kernel`, the broadcast kernels built with
`_broadcast_indices`) and plans built from Python values stay in Python.

An asset file ends with one newline that is not part of the kernel.
`load_kernel` drops that newline and reads CRLF as LF, so an editor or a
checkout cannot change a kernel's text.
Nothing is cached across an edit, so `kbox iterate` (which watches every asset
a test's registry read) picks up an edited asset. `importlib.reload(registry)`
re-runs only `registry.py`. That re-reads the assets that the `register()`
functions of the `_ops_*.py` modules load, but not the kernels that
`_registry_core.py` loads when it is imported (`_IDENTITY_COPY_KERNEL`,
`_FILL_KERNEL`, `_SOFTMAX_KERNEL_TEMPLATE` and others), and it sees no Python
edit to `_registry_core.py` or an `_ops_*.py` module. To pick up everything,
reload `_registry_core`, then the `_ops_*` modules, then `registry`, or start a
new process.

## Precision variants

`registry.py` is the **FP32 correctness reference** (not a perf target). The
sibling variants construct complete entries from it before publication, so
the base owns shapes / input domains / aten references. Each variant owns
its plan and dispatch binding; live source and plan overrides remain visible:

- `_registry_ptx.py` (`OPS_PTX`) — FP32, inline-PTX, IEEE-exact.
- `_registry_ptx_fast.py` (`OPS_FAST`) — FP32, approximate/vectorized (perf).
- `_registry_ptx_bf16_safe.py` (`OPS_BF16`) — bf16 I/O, f32 accumulation (perf).
- `registry_f64.py` (`OPS_F64`) — **FP64**, kernels auto-converted f32→double.
  222 ops (`OPS_F64`) validate vs torch-f64 (elementwise + most backward
  kernels bit-exact; matmul/conv/reductions/SDPA within an "FP32 + a few bits"
  bar). It reuses the base inputs/references via the **f64 precision mode**:
  validate an op by submitting its f64 kernel against the base `aten_<op>` task
  with `validation_overrides={"precision":"f64"}` (upcasts base f32 inputs to f64
  and compares in f64). Only 1 op remains in `registry_f64._SKIP`
  (`_fused_rms_norm` — finite inputs bit-exact, but special-value inf/nan cases
  diverge from torch's NaN semantics). The backward ops once skipped here were
  unblocked by making their base refs dtype-agnostic; SDPA by a `_PRE_CONVERT`
  hook that strips its TF32 simulation (correct for f32-vs-torch, wrong at f64).
  Sweep coverage: `kbox batch --registry kernelbox.ref_kernels.registry_f64
  --precision f64` on a local CUDA box.

## Validation

Run registry validation from `studio/kernelbox` on Linux/CUDA:

```bash
kbox batch --registry kernelbox.ref_kernels.registry --seeds 2 --sizes
kbox batch --registry kernelbox.ref_kernels.registry_f64 \
    --seeds 2 --sizes --precision f64
```

`kbox batch --registry` validates real kernels with multi-seed and size
fuzzing, and reports placeholder copy-body kernels as skipped.

## Editing the registry

Count the entries with
`python -c "from kernelbox.ref_kernels.registry import OPS; print(len(OPS))"`.

Build sources, plans, callbacks and semantic variants before an entry reaches
`OPS`. Shape policy and tolerances belong to the precision constructor. The
publication tests capture each entry's first published value and reject later
changes; callers can still replace live entry fields at runtime.

- **Never reintroduce per-op `aten_*.py` files.** They drifted from
  `registry.py` and were deleted.
- **No `fuzz_atol >= 1e20`.** NaN/inf mismatches are never tolerated; the old
  carve-out is gone, and `extra-tests/kernelbox/test_kbox_batch_compare.py`
  pins its absence.
- **FP64 entries (`registry_f64.py`) run under the tightened budget**
  (`_F64_TIGHTEN = 1e-5` in `kernelbox/batch_cli.py`): tolerances scale down by
  1e-5, so write kernels bitwise faithful to ATen. The tightening caught
  hardsigmoid and hardswish inheriting ATen CUDA's f32-rounded `one_sixth`;
  the fix was ATen-exact arithmetic, not a looser budget.
- **Variant `expected_fn` closures derive sizes from `d` (the runtime dims),
  not from static constants.** The split-family entries break this and
  false-fail numscope on fuzzed shapes.
- `dim(values=(...))` pins constrain the DSL generators (`shape_cases`,
  `_perf_dim_value`) but not the frozen hidden-task artifacts, whose
  `fuzz_shapes` may exceed the pins on purpose (numscope consumes them;
  embedding_bag's oversized fuzz shape is wanted). Regenerating those
  artifacts changes what is validated: treat it as a reviewed change.
- `expected=` callables run under both eager and `make_fx` symbolic tracing
  (the depmap cross-check), and calling `int()` on a tensor dim inside one
  specializes every shape symbol. That is why the registry resolves
  `dims_from_inputs` lazily (`kernelbox/raw_aten.py`, `needs_dims`); do not add eager
  `int(...)` shape math to `expected` lambdas.
- `registry_variants.py` is the one map from variant name (base, ptx, fast,
  bf16, f64) to (module, OPS attribute) for the `scripts/` controllers. It is
  lazy on purpose: importing `registry_f64` constructs and converts the
  precision registry, so never import a registry module at its module level.

### Validating an entry, cheap to expensive

1. CPU: the entry imports and its shapes build
   (`.venv/bin/python -c "from kernelbox.ref_kernels.registry import OPS; ..."`
   from `studio/kernelbox`).
2. One op on a GPU: `kbox batch --registry -f <op>`. This is the cheap
   iteration loop; batch registry edits before the full gates.
3. The batch gates on a local CUDA box, as in Validation above. The numscope
   microscope is `.venv/bin/python scripts/aten_fp32_numscope.py`, and
   `kbox batch --manifest PATH` records which variant ran for each op.

### Tolerances

The gate compares NaN-aware `atol + rtol * |expected|`. `fuzz_atol` and
`fuzz_rtol` apply only to the seed-0 special-value case, so tight tolerances
do not leak into the `rand_N` cases. For FP64 and accuracy work think in ULPs
and bits, not a looser `atol`. [FUZZ_EDGE_CASES.md](FUZZ_EDGE_CASES.md) lists
the ops with wider special-value budgets and why.
