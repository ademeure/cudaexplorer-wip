# torchgraph agent reference

The guide ([AGENTS.md](../AGENTS.md)) keeps the commands and rules every session in this directory needs. This file holds the reference it points to, moved word for word from the guide, so read the section a task needs.

## torchgraph/AGENTS.md

`torch_graph` captures a PyTorch model's ATen (PyTorch's low-level op set)
forward and backward graphs, exports them as editable Python, installs
edited graphs back into the model, and hands op dumps to KernelBox. The
directory is `torchgraph/`; the import package is and stays `torch_graph`.

### What it is

- Managed capture: `patch()` hooks `torch.compile`; each compiled call picks
  a variant key, loads or captures an ATen program, and installs it.
- Export: the captured program as Python plus a `.meta` mutation sidecar,
  H5 tensor dumps, IR JSON, an HTML visualizer and an editor.
- Install: rebuilds an `autograd.Function` from an exported (possibly
  hand-edited) program, optimizer capture and replay included.
- Op dumps (`torchgraph-opdump@2` H5) are the handoff to KernelBox,
  KernelScope and numscope; `tg_opdump/` (numpy and h5py only, never torch)
  is their one reader.

### How it works

```
python -m torch_graph install train.py        (_install_cli.py: import auto_install, runpy the script)
  torch.compile(model) -> _CompiledModelProxy (auto_install.py); a function -> _CompiledFnProxy (_ai_fn_proxy.py)
  each call: variant key (_ai_keys.py) -> .torch_graph_cache/<stem>.py + .meta  (_ai_files.py)
    hit:  install.py:build_aten_forward rebuilds the autograd.Function from the (edited) file
    miss: _capture_variant -> export.py:capture_aten_graphs (aot_autograd) -> export_aten_program
python -m torch_graph dump script.py          op_dump.py:dump_grouped_tensors -> _op_dump_write.py -> H5
python -m torch_graph kbox dump.h5            kbox_render.py: grp_*.py `kbox iterate` scripts (local GPU)
                      kbox dump.h5 --remote   kbox_remote.py:build -> request.json of run_cubin items
python -m torch_graph kbox-submit DIR         kbox_remote.py:submit -> KernelBox MCP (priority background)
```

### Entry points

- `python -m torch_graph` (`__main__.py:main`): `<script.py>` (extract,
  `auto.py`), `install`, `dump`, `kbox <h5>`
  (`--list|--group SEL|--all|--chain|--remote`), `kbox-submit <dir>`.
  `torch_graph.explain()` is Python only.
- `auto_install.py`: `patch`, `unpatch`, `configure`, `install_from_file`,
  `install_fn_from_file`, `register_optimizer`. `export.py`:
  `capture_aten_graphs`, `export_aten_program`. `install.py:install`;
  `standalone.py` writes a self-contained training script from the cache.
  Recipe: [docs/EXTRACT_MODIFY_RUN.md](EXTRACT_MODIFY_RUN.md) §8.
- `tg_opdump.open(path)` returns a `Dump`; `tg_opdump.decode` turns a stored
  array into its true dtype.
- `extract_repo.py` + `recipes/*.py`: capture a third-party repo.
- `torch_graph.cuda_ref_kernels` is a permanent alias of
  `kernelbox.ref_kernels`, which other code imports, so keep both names.

### Common tasks

| Task | Start at | Proof |
|---|---|---|
| Fix capture, variant keys or cache | `auto_install.py:_CompiledModelProxy._capture_variant` and `_ai_fn_proxy.py:_CompiledFnProxy._capture_variant` (both) | the capture gate in [TESTS.md](../TESTS.md) |
| Fix export codegen or mutation layout | `export.py:export_aten_program`, `_export_codegen.py`, `_aot_mutation.py` | `tests/test_buffer_mutation.py`, `tests/test_install.py` |
| Fix install of an edited program | `install.py:install`, `_build_slot_specs` | `tests/test_install.py`, `tests/test_install_from_file_num_real_outputs.py` |
| Change the op-dump format | `op_dump.py`, `_op_dump_write.py`, `tg_opdump/`, `docs/OPDUMP_FORMAT.md` | `tests/test_tg_opdump.py`, `tests/test_opdump_golden.py` |
| Change rendered kbox scripts or remote items | `kbox_render.py`, `kbox_remote.py` | `tests/test_kbox_render.py`, `tests/test_kbox_remote.py` |
| Edit a CUDA reference kernel | `studio/kernelbox/python/kernelbox/ref_kernels/` (never here) | `tests/test_cuda_ref_registry.py` |
| Refresh `aten_variant_coverage.json` | `scripts/audit_aten_variants.py` (imports kernelbox) | `tests/test_aten_variant_audit.py` |

### Test tiers

- cpu: `python -m pytest extra-tests/torchgraph -q` from the repository root,
  in an environment with the `torch` extra ([TESTS.md](../TESTS.md)).
- gpu: the same command on a host with a local CUDA device (tests gated on
  `torch.cuda.is_available()` or marked `gpu`; a remote KernelBox boundary
  does not run them).
- A capture change runs the sibling capture suites together
  ([TESTS.md](../TESTS.md) "Focused capture gates": `test_capture_edges.py`, `test_capture_ir_regressions.py`, `test_capture_explain_regressions.py`,
  `test_auto_install.py`, `test_install.py`, `test_multi_step.py`,
  `test_standalone.py`, `test_buffer_mutation.py`).
- The fixture rules are TESTS.md's "Rules for adding or editing tests".

### Invariants

These break silently. Check them before merging a capture change.

1. Forward output layout is `(buffer_mutations..., real_outputs...,
   saved_for_backward...)`. `num_mutations` is aot's exact
   `mutated_inp_runtime_indices` when available, the structural formula
   otherwise. The formula overcounts with extra non-differentiable outputs
   (it can write a loss into a buffer): keep both signals.
2. Backward saved values: non-tensors (SymInts) first, then tensors; a
   surplus at the front is escaped outputs (`install.py:_trim_saved_to_expected`).
3. Variant keys include non-tensor values (bools, floats, strs, ints 0/1;
   other ints only when proven baked by dynamo `LocalSource` guards).
   Objects key by a content spec, never by default `repr()` (address reuse
   gives a silent wrong variant). The guard spec is in the cache filename.
4. Never overwrite a user's `.py`: one without meta, or corrupt, is moved to
   `.py.orphaned`. `configure()` merges into `_config`; whatever snapshots
   config restores the object itself.
5. SymInt concretization is global and irreversible: `int()` on a SymInt
   during export happens only after forward and backward codegen.
6. Call `_utils.is_fake(t)` before `.data_ptr()`, `.tolist()`, `.numpy()`
   or a pickle on any tracing path (FakeTensors pass `untyped_storage()`).
7. Placeholders do not follow `named_parameters()` order. Slots route by AOT
   input descriptors (`capture.primal_names`), then by data pointer; never
   by position.
8. Lifted constants (module-global tensors dynamo lifts into the primals,
   e.g. flex_attention `BlockMask` tensors) are a third slot kind: matched by
   `data_ptr()`, saved as `<stem>_consts.pt`, re-bound at install, never
   counted as user inputs.
9. Param-slot naming is one transform used twice:
   `_utils.param_slot_identifier` in export, reversed in
   `install._build_slot_specs`. A second implementation misreads
   non-identifier paths as user inputs
   (`test_auto_install.py::test_top_level_sequential`).
10. See the guide's Rules. Side-effect-free helpers live in `_aot_mutation.py`.

### Pitfalls

The guide's Rules hold the proxy, recapture, `.meta`, `kbox` extra and generated-file rules. What they
leave out:

- Known holes, not bugs: multi-fragment install fails loudly (export
  works); ints nested in tuple or list args keep type-only keys;
  `_CompiledFnProxy` calls with unspeccable args run eager with a
  once-per-process warning.
- `export_aten_program`'s multi-fragment device-fixup regex matches only
  `torch.tensor/randn/zeros/ones/empty/full`, never `torch.arange`.
- `aten_variant_coverage.json` is 18k lines, pinned by a freshness test, and
  `h5web_bundle/h5web_bundle.js` is 5.5 MB minified, embedded by the visualizer.

### Data and env overrides

- `.torch_graph_cache/` in the user script's cwd: per variant a `.py`,
  a `.meta` JSON and `<stem>_consts.pt`.
- `TORCH_GRAPH_*` knobs (`DEVICE`, `CLONE_LIMIT_BYTES`, `RECORD_LIMIT_BYTES`,
  `RECORD_SKIP_VIEWS`, `DUMP_FP16_SAFE`, `DUMP_PORTABLE`) are rows in
  `core/rsi_core/env.tsv`.
- The base distribution is the light reader: it needs no PyTorch and no other
  package of this repository (`extra-tests/torchgraph/test_packaging.py`).
- Installing torchgraph (the `torch`, `kbox` or `remote` extra):
  [docs/EXTRACT_MODIFY_RUN.md, "Install"](EXTRACT_MODIFY_RUN.md#install).

### Directory map

| Path | What |
|---|---|
| `torch_graph/auto_install.py`, `_ai_*.py` | the managed workflow (proxies, keys, files, replay); the most change-dangerous code |
| `torch_graph/export.py`, `_export_*.py`, `_aot_mutation.py`, `capture.py` | capture and codegen; mutation-layout helpers |
| `torch_graph/install.py`, `_install_cli.py`, `standalone.py` | install, the install CLI, standalone scripts |
| `torch_graph/{ir_json,condense_ir,editor,uniquify,extract,explain,visualizer,inspector}.py`, `h5web_bundle/` | tools downstream of capture |
| `torch_graph/{op_dump,_op_dump_write,tensor_dump,kbox_render,kbox_remote}.py` | H5 dumps and the KernelBox handoff |
| `torch_graph/cuda_ref_kernels/` | the import-hook alias of `kernelbox.ref_kernels` |
| `tg_opdump/` | the one op-dump reader (torch-free) |
| `scripts/`, `recipes/`, `extract_repo.py` | variant audit, registry equivalence; third-party repo capture |
| `tests/`, `examples/` | the suite, examples |

## Rules that left the guide

The guide once carried these rules. It now keeps only what a newcomer breaks without a check
noticing, so where this file says "See the guide's Rules", the rule may be one of these. Each is unchanged
from the guide unless it says otherwise, and its paths are relative to the guide's directory.

- Read the variant's `.meta` (`variant_guard_spec`, `num_mutations`, `forward_source_hash`) before suspecting
  the dispatcher.
- Keep `tg_opdump/` on numpy and h5py, never torch.
- Edit CUDA reference kernels in `studio/kernelbox/python/kernelbox/ref_kernels/`, never here.
- Never hand-edit `aten_variant_coverage.json` (from `scripts/audit_aten_variants.py`) or the vendored
  `h5web_bundle/h5web_bundle.js`, and grep around them rather than read them.
- Use the `remote` extra for hosted-only checks, because the `kbox` extra pins `torch>=2.12,<2.13` and replaces
  a newer torch.
- Batch GPU validation at a natural gate, never one run per fix.
- Restore `ai._config` (the object), the patched state, the registries and `torch._dynamo.reset()` in a
  fixture that touches `auto_install` ([TESTS.md](../TESTS.md)).
