# torch_graph — Architectural Specification

Canonical reference for the `torch_graph/` package: what it guarantees today
and how it works. Workflows: `docs/EXTRACT_MODIFY_RUN.md` (user flow) and
`docs/TORCH_GRAPH_TO_KERNELBOX.md` (the KernelBox boundary). The known
limits are listed under "Known weaknesses" below.

## Purpose

`torch_graph` captures PyTorch programs at the aten op level, exports them as
editable Python files, and re-installs the edited files into the live model,
so any operation can be replaced (fused Triton, custom CUDA, numpy, anything)
without leaving the original training script. `torch.compile` output cannot
be edited or stepped through; a `torch_graph` capture is a normal Python file.

Consumers:

- **End users**: `python -m torch_graph install train.py` intercepts
  `torch.compile` and writes hand-editable forward, backward and optimizer
  aten files. Re-running the script picks up the edits.
- **`scripts/`**: the aten variant audit, registry equivalence and the
  viewer refresh. The nanoGPT, llm.c and nanochat entry points are in
  `recipes/`.
- **KernelBox**, downstream: `kbox_render.py` and `capture_artifacts.py`
  emit KernelBox test scripts from captured tensor dumps.
- **`tests/`**: the suite uses the same capture APIs to assert bit-identical
  forward, backward and optimizer replay against eager.

## Public API (the contract)

The barrel re-export is `torch_graph/__init__.py`; its docstring gives every
name a tier (**Stable**, **Experimental**, **Legacy**). Plain
`import torch_graph` does not patch `torch.compile` (see "The torch.compile
patch").

### `install()` (install.py) — Stable

```python
install(model, aten_module, *, validate=True, param_paths=None,
        num_real_outputs=1, num_mutations=0, mutated_buffers=None,
        user_input_order=None, compile=False) -> None
```

- Replaces `model.forward` with an `autograd.Function` that runs
  `aten_module.forward` and, on `loss.backward()`, `aten_module.backward`.
  Parameters are read live through dotted-path getters, so optimizer steps
  flow through. Buffers named in `mutated_buffers` are written back with
  `copy_()` under `torch.no_grad()`.
- SymInt placeholders are found by signature inspection and resolved at call
  time from the matching tensor's shape. `user_input_order` maps aot's
  user-input placeholder order back to forward-call positions (`None` =
  a SymInt slot with no call position). `compile=True` wraps the loaded
  forward and backward in `torch.compile(backend="inductor")`.
- Sets `model._original_forward`, `forward`, `_aten_installed`,
  `_aten_param_paths`, `_aten_module`. Pair with `uninstall(model)` to
  restore.
- Raises `ValueError` if `param_paths` is empty after docstring parsing, or
  if `validate=True` and a parameter shape disagrees with the aten forward's
  annotation.

### `explain()` (explain.py) — Stable

`explain(model, *args, verify=False, profile=False, dynamic=False,
verbose=True, **kwargs) -> ExplainResult`. One-shot capture and inspect:
counts params and buffers, runs `capture_aten_graphs()`, builds a
`GraphInspector` over forward and backward, optionally verifies against the
model and probes CUDA peak memory. Prints the summary when `verbose=True`.
Re-raises capture errors; `profile=True` collects nothing without CUDA.

### `extract_training_step()` / `extract_function()` (extract.py) — Stable

```python
extract_training_step(model, sample_args, sample_kwargs=None, loss_fn=None,
    optimizer=None, warmup_steps=0, steps=None, get_batch=None,
    output_dir="outputs", prefix="model", max_intermediates_mb=None,
    storage_dtype=None, device="cpu", triton=False, record_real_tensors=True,
    record_filter=None, capture_optimizer=False, graph_only=False,
    step_fn=None) -> dict[str, Any]
```

Runs a real training loop for `warmup_steps`, then captures aten forward and
backward (and optionally the optimizer) at one step or at every step in
`steps`. Returns `capture` (single) or `step_captures` (multi),
`loss_values` and `files` (`.py`, `.pt`, `.html`, optional `.h5`). An
optimizer without `param_groups` / `zero_grad` passes `step_fn=`, a zero-arg
callable doing one step. `extract_function` captures any callable without an
optimizer. `triton=True` without CUDA raises `RuntimeError`. Used by
`recipes/*.py` and `test_models.py`.

### `GraphEditor` (editor.py) — Experimental

Built from a `CapturedGraph` or a `GraphModule`: `replace_op`,
`replace_all_ops`, `remove_node`, `insert_after`, `insert_before`, `rewire`,
`fuse_nodes`, `add_logging`, `compile`, `validate`, `diff`, `undo` (a
50-deep undo history). `compile()` lints and recompiles, and returns the
same `GraphModule` it mutates, so deep-copy for a snapshot. `add_logging`
works: `recompile()` regenerates source and keeps zero-user nodes
(`tests/test_editor.py`). Not used by the production pipeline.

### `save_standalone_training()` (standalone.py) — Stable

```python
save_standalone_training(model, optimizer, cache_dir, *, model_aten_path=None,
    opt_aten_path=None, output_dir=None, num_steps=5, sample_inputs=None) -> Path
```

After the step-1 capture, writes a self-contained training script: initial
params, optimizer state, and a program that runs the captured forward,
backward and optimizer files for `num_steps`. It imports nothing from
`torch_graph` or the user's code. Supports monolithic optimizer capture
(AdamW, SGD) and inner-fn capture (MuonAdamW with `@torch.compile`'d
helpers). Finds the aten files in `cache_dir` when not given. Raises
`FileNotFoundError` when the model aten file is missing, `ValueError` when
the `.meta` sidecar lacks `primal_names` (a stale capture), and
`RuntimeError` when an inner-fn variant binds a tensor kwarg (the replay
plan is positional-only). Tested in `tests/test_standalone.py`.

### The torch.compile patch (auto_install.py) — Stable

Entry points: `configure(**kwargs)` (the module-global `AutoInstallConfig`:
cache dir, dynamic shapes, H5 dump, optimizer capture and replay,
`exit_after_capture`, batch shrink, inductor backend, `save_json_ir`, ...);
`patch()` / `unpatch()`; `reset()`; `status()`; `install_from_file(model,
aten_path, ...)`; `install_fn_from_file(aten_path, ...)`.

- **Importing `torch_graph.auto_install` runs `patch()`.** It replaces
  `torch.compile` (returning `_CompiledModelProxy` or `_CompiledFnProxy`)
  and `torch.optim.Optimizer.__init__` (which wraps `step()` for capture).
  This is by design for `python -m torch_graph install`. The mutation-layout
  helpers therefore live in the side-effect-free `_aot_mutation.py`, so
  `export.py` can use them without triggering the patch.
- `install_from_file` resolves the mutation layout from, in order: the
  caller's `num_mutations` / `mutated_buffers` / `user_input_order`, the
  adjacent `.meta` sidecar, `num_mutations=0` only for a model with NO
  buffers (logged), else `RuntimeError`. It never guesses for a
  buffer-bearing model.
- Errors: `_patched_compile` raises `TypeError` for an argument that is
  neither a module nor callable. A higher-order-op capture error warns and
  falls back to eager; other capture failures remove partial cache files and
  re-raise. An argument with no stable content fingerprint
  (`_UnspecableArgError`) skips capture: warn once per type, run eager.
- Eval mode captures eval-time aten files for editing, but installs them only
  when the user modified them (decomposed aten ops run 2-5x slower than
  PyTorch's fused eager kernels).

### IR JSON, visualizer, op_dump — Experimental

- `capture_to_ir_json(capture, *, annotate=True, include_unique_groups=True)`,
  `graph_to_ir_json`, `save_ir_json`. Schemas: `torch_graph.ir_json/v1`
  (graphs) and `torch_graph.ir_json_bundle/v2` (a capture: every section has
  a `fragments` array; v1-compat top-level keys mirror `fragments[0]`). All
  fragments serialize; only the rich cross-graph annotations are
  fragment-0-only.
- `GraphVisualizer(graph_or_capture).save_html(...)`: a self-contained HTML
  view with optional embedded H5 data (h5web). `target_kernels={name:
  [node, ...]}` overlays manual op groups that may overlap.
- `dump_grouped_tensors(capture, path, *, group_by="line",
  which="forward", ...)`: H5/PT dumps grouped by source line, FX module, op
  category or Triton kernel. `which="both"` namespaces every root `fw__` /
  `bw__`; flat single-kind and legacy dumps stay readable.
  `dump_model_ops` is the flat per-op dump; `python -m torch_graph dump` is
  the CLI.

### Capture core — Stable

- `capture_aten_graphs(model_or_fn, *args, run_backward=True,
  dynamic=False, triton=False, use_inductor=False, offload_saved=False, ...)
  -> (output, AtenCapture)`, built on `aot_module_simplified`. The compiled
  call runs inside `_collect_aot_mutated_input_indices`, so aot's exact
  per-input mutation flags land on `capture._aot_mutation_records`; ints
  that surfaced as dynamic SymInt inputs land on
  `capture._dynamic_scalar_arg_names`.
- `capture_optimizer_aten(optimizer, ...) -> AtenCapture`.
- `export_aten_program(capture, py_path, *, skip_weight_stubs=False, ...,
  write_meta=True)` writes the editable `.py` and `.pt` weights (with a
  module-level stub per weight, so it runs standalone; `True` drops the stubs
  for a program fed the live parameters, as `auto_install` does), plus, for a
  single-fragment capture, a `.meta` sidecar (`num_mutations`,
  `mutated_buffers`, `user_input_order`, `primal_names`, `file_hash`). When
  mutations exist but their exact aot identity was not captured, the
  mutation keys are omitted and `install_from_file` fails loudly.
  Multi-fragment exports write no sidecar.
- `AtenCapture`: `forward_graphs`, `backward_graphs`, `primal_names`
  (`None` = a user input, a string = a param or buffer path),
  `per_frag_primal_names`, `source_map`, `triton_capture`,
  `optimizer_capture`, and the two capture-side stashes above.

## Internal architecture

### Capture flow

```
user script
  ├─ import torch_graph.auto_install        ← patches torch.compile globally
  ├─ compiled = torch.compile(model)         ← _CompiledModelProxy
  └─ loss = compiled(x, y)
        ├─ proxy.__call__
        │     ├─ _variant_key(args, kwargs, training, dynamic): dynamic keys
        │     │    carry a guard_spec (non-tensor arg values, tensor
        │     │    dtype/device/rank, content-keyed objects)
        │     └─ _refine_key: applies a known baked-int refinement
        ├─ first call: _capture_variant
        │     ├─ deepcopy the model (keeps RNG undisturbed)
        │     ├─ capture_aten_graphs under _collect_aot_mutated_input_indices
        │     │    (fw/bw compilers append AtenGraphs; aot_backend records
        │     │     primal_names by data_ptr and the dynamic-scalar sources)
        │     ├─ _apply_int_bake_refinement: ints dynamo baked become
        │     │    value-keyed; key and cache path move to the refined variant
        │     ├─ num_mutations: the exact aot count overrides the formula
        │     ├─ mutated buffers: exact identity, else a provably-safe
        │     │    structural guess, else a loud RuntimeError
        │     ├─ export_aten_program → <variant>_aten.py
        │     ├─ _write_meta → .meta sidecar
        │     └─ _save_capture_artifacts: optional .json IR, .html, .h5
        ├─ later calls: _try_load_from_cache → _load_variant staleness checks
        │    → install via build_aten_forward
        └─ install.py: an autograd.Function wraps forward and backward
```

### Multi-fragment captures

Graph breaks (`torch._dynamo.graph_break()`, data-dependent control flow,
HuggingFace `DynamicCache`) give 2+ forward and 2+ backward fragments.
Backward order is **reversed**: `backward_0` pairs with `forward_(n-1)`.
`_export_multi_fragment` writes `forward_0()`, `forward_1()`,
`backward_0()`, ... and one entry function chaining them, with no `.meta`
sidecar. **Multi-fragment captures cannot be re-installed** (weakness 1).

### The four footguns and their defenses

1. **SymInt concretization is irreversible.** `int()` on a SymInt
   concretizes every related symbolic dimension. `export_aten_program()`
   generates the forward and backward code BEFORE the weight loop that calls
   `int()`; moving the weight loop earlier silently breaks dynamic shapes.
2. **FakeTensor detection.** From PyTorch 2.10, `untyped_storage()`
   succeeds on FakeTensors and `tolist()` yields symbolic names.
   `_utils.is_fake(t)` is the single gate before `.data_ptr()`, `.tolist()`,
   `.numpy()` or pickling.
3. **The device fixup regex in multi-fragment export** adds `.to(_device)`
   to inline tensor constants. It must NOT match aten ops such as
   `torch.arange` inside source-annotation comments: no cross-line greedy
   match, comment lines skipped, verbs limited to
   `torch.tensor|randn|zeros|ones|empty|full`.
4. **Primal ordering.** `aot_autograd` does NOT keep `named_parameters()`
   order, and user inputs can sit at any position. `capture.primal_names` is
   rebuilt from the FX placeholder order by matching `data_ptr()` against
   the live params and buffers inside `aot_backend`.

### Optimizer capture

`Optimizer.__init__` is patched. On the first `step()`,
`_wrap_optimizer_step` chooses a path by `_has_inner_compiled_fns`:

- **Monolithic** (SGD, AdamW): `_do_optimizer_capture` writes the aten
  `.py` and puts `slot_info` and `mutated_slot_indices` in the `.meta`.
  With `replay_optimizer=True`, steps 2+ run `_run_optimizer_replay`, which
  rebuilds optimizer state by `data_ptr` and writes back with `copy_()`
  under `torch.no_grad()`.
- **Inner-fn** (MuonAdamW, helpers like `adamw_step_fused`): each helper's
  `_CompiledFnProxy` captures on its own. With replay, step 1 builds an
  `_InnerFnReplayPlan` and steps 2+ replace the optimizer's outer loop
  (step counters, `_muon_lr_t`, `torch.stack` / `_foreach_copy_` for muon
  groups, dispatch through the captured graphs).

The `_capture_depth` counter is mandatory: while an outer optimizer is being
captured, a helper's `_CompiledFnProxy.__call__` must short-circuit to
`self._fn`, or it captures again inside the capture.

### Cache layout

`_config.cache_dir` defaults to `.torch_graph_cache/` (relative to cwd).

| File | Producer | Purpose |
| --- | --- | --- |
| `<key>_<variant>_aten.py` | `export_aten_program` | editable forward and backward |
| `<key>_<variant>_aten.meta` | `_write_meta` | JSON: file_hash, variant_guard_spec, forward_source_hash, primal_names, num_mutations, num_real_outputs, mutated_buffers, user_input_order, input_shapes, dynamic (slot_info for optimizers) |
| `<key>_<variant>_aten.py.orphaned` | `_orphan_cache_file` | a `.py` whose `.meta` was missing or corrupt, moved aside before recapture |
| `<key>_<variant>_aten.{json,html,h5}` | optional | IR JSON, visualizer, tensor dump |
| `optimizer_<class>_<key>_aten.py` | `_do_optimizer_capture` | whole-step or inner-fn graphs |
| `optimizer_<class>_<key>_aten.pt` | `export_aten_program` | the step's recorded inputs, for inspection only (never read back); written only when real tensors are recorded (`record_real_tensors` or `replay_optimizer`), never with `skip_pt` |
| `training_summary.json` | `_write_training_summary` | per-step losses: at the `verify_steps` exit, or at process exit for `record_steps` |

- `<key>` (`_model_cache_key`): a SHA-256 prefix over the class qualname and
  the name, shape and dtype of every param and buffer, so an architecture
  change invalidates the cache.
- `<variant>` (`_variant_suffix`):
  `<n_args>a[_<sorted_kw_names>][_<guard_digest>]_<train|eval>`. Dynamic keys
  with a non-trivial guard embed `sha256(repr(guard_spec))[:8]` (static keys
  a shape digest), so distinct guard variants never clobber one path.
  `_variant_legacy_suffix` is the pre-upgrade name, a load-path fallback.
- Staleness checks on load (`_load_variant`), skipped for user-modified
  files (which load with a loud warning): a `.meta` with neither
  `variant_guard_spec` nor `forward_source_hash` is a pre-2026-06 cache,
  invalidated once, loudly; a changed `variant_guard_spec` recaptures; a
  changed `forward_source_hash` recaptures (forward body only: helper-method
  edits need a manual cache clear).
- A `.py` with a missing or corrupt `.meta` is never loaded and never
  overwritten in place; it is renamed `.py.orphaned` first.
- `_CompiledFnProxy` caches carry `_COMPILED_FN_CACHE_SCHEMA`; a mismatch
  recaptures. Model `.py` files have no schema integer: `_has_user_modified`
  (content hash) plus the checks above tell "codegen changed" from "user
  edited".

### Standalone training scripts

`save_standalone_training()` writes a script that loads the saved params and
optimizer state, imports the captured aten modules, and runs them. Monolithic
optimizers classify each forward placeholder through the `.meta`
`primal_names` and `slot_info`; inner-fn optimizers serialize the
`_InnerFnReplayPlan` (its contract is `call_order: list[int]`; tensor kwargs
fail loudly) and regenerate the outer loop. SymInt placeholders resolve from
`sample_inputs` shapes. The script depends on PyTorch only.

## Known weaknesses (current)

1. **Multi-fragment captures cannot be auto-installed.** The multi-fragment
   file format has no single "Parameter mapping:" section, so
   `_load_variant` raises `Cannot determine parameter mapping`. Graph-broken
   models (HF GPT2) pass the syntax checks but not the live install path.
   It is out of scope for now.
2. **IR JSON annotations are fragment-0-only.** Every fragment serializes,
   but the cross-graph annotators (grad_of, optimizer links) see one graph
   pair; other fragments get name-based `backward_users`.
3. **`offload_saved` probes `num_real_outputs`.** Tensor and tuple outputs
   are probed; ModelOutput-style dataclasses fall back to 1 with a warning,
   so HF multi-output models with `offload_saved=True` can misclassify real
   outputs as saved-for-backward.
4. **The auto-patch on import** of `torch_graph.auto_install` (above).
5. **Buffer identity** is defended in depth: exact aot flags, then observed
   value diffs, then the structural guess only when provably safe, else a
   loud error. The old "first N buffer primals" helper
   (`_find_mutated_buffer_paths`) is deprecated.
6. **`num_mutations`**: the exact aot count overrides the structural formula
   when available; the residual risk is drift in torch internals. Tests
   cover 0 and 2 mutations, not 3+ or wrong counts.
7. **No direct tests** for some public helpers (`inspector.py`,
   `capture_artifacts.py`), and FX-level legacy names (`GraphCapture`,
   `capture_graphs`) stay in `__all__`, used only in `examples/`.
8. **Variant-dispatch holes**: ints nested in tuple or list args keep
   type-only keys, so a nested control-flow int can replay the wrong branch;
   object args with dynamo-lifted tensor or float attributes crash loudly at
   replay. Behaviour spec: `extra-tests/torchgraph/test_capture_edges.py`.

## Direction

The release target, detailed in the archived full text: an explicit tier
per name (partly done in `__init__.py`); multi-fragment as the one export
path (`AtenCapture.fragments`), which removes weaknesses 1 and 2; an opt-in
`torch.compile` patch; a schema integer and migration table on cached `.py`
files; the implicit layouts as dataclasses in `torch_graph.contracts`; and
`auto_install.py` split into proxies and optimizer replay.
