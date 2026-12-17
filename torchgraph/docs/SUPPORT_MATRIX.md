# torch_graph support matrix

This page says, for each public surface of `torch_graph`, whether it is supported, partly supported, or
refused on purpose. A refused surface must fail with a clear error rather than half-work. The reasons
and the internals behind each row are in [SPEC_TORCH_GRAPH.md](SPEC_TORCH_GRAPH.md), whose "Known
weaknesses" list is the one that `torch_graph`'s own error messages point to. KernelBox, which runs the
reference kernels and the rendered test scripts, documents its own surfaces under `studio/kernelbox/`.

The statuses are:

- **Supported**: it works, it is tested, and the API is stable.
- **Partial**: it works in the cases named, and warns or fails outside them.
- **Refused**: it raises a clear error, by design.
- **Experimental**: it works in the tested configurations, and its behaviour may still change.

Tests named below live in `extra-tests/torchgraph/`.

## Capture

| Surface | Status | Notes |
|---|---|---|
| `torch.compile(model)` with the `auto_install` patch | Supported | The main workflow. It captures the forward, backward and optimizer aten graphs, and the suite checks replay against eager. |
| Forward-only capture (`model.eval()`) | Supported | No backward graph is generated. Eval-time files are installed only after you edit them, because decomposed aten runs slower than PyTorch's fused eager kernels. |
| Models that mutate buffers (BatchNorm running stats and the like) | Supported | Mutations are functionalized and written back with `copy_()` under `torch.no_grad()`. |
| Dynamic shapes (`dynamic=True`) | Supported | Forward and backward work for `view(B, ...)` patterns, on CPU and CUDA. |
| Multi-fragment export (graph breaks give two or more subgraphs) | Partial | `capture_aten_graphs` plus `export_aten_program` write one program that chains the fragments. No `.meta` sidecar is written, so the result cannot be installed. |
| Multi-fragment install | Refused | `capture_and_install` and the `auto_install` proxies raise `RuntimeError` and name the export path instead. Nothing is installed partially. |
| `flex_attention` and other higher-order ops | Experimental | Captured through `compile_hop`. Backward needs CUDA, because PyTorch has no CPU backward for `flex_attention`; `test_auto_install.py::test_flex_attention_no_name_collision` is a GPU test. |
| HuggingFace models (GPT-2, BERT and others) | Experimental | The tested recipes in `test_models.py` work. A model whose cache causes graph breaks can be exported but not installed. |
| Custom ops (`torch.library.Library`) | Experimental | `custom_ops.py` records registrations so that exported files reproduce them. The namespace helpers and the emitted imports are tested (`test_custom_ops_helpers.py`, `test_capture_ir_regressions.py`); a full round trip of an exported file with a custom op is not. |
| Triton kernels inside user models | Partial | `triton.py` captures inline Triton blocks. Complex Triton patterns may need manual edits to the captured `.py`. |

## Install and replay

| Surface | Status | Notes |
|---|---|---|
| Forward replay through the aten graph | Supported | The module's `forward` is rebound to a `torch.autograd.Function`, and parameters stay live. |
| Backward replay | Supported | Parameters flow live, so optimizer updates work. Saved values are reordered as `aot_autograd` expects, non-tensors first. |
| Whole-step optimizer capture and replay (AdamW, SGD) | Supported | The first `optimizer.step()` is captured through the patched `Optimizer.__init__`; steps 2 and later replay through aten with `replay_optimizer=True`. |
| Inner-function optimizer capture (MuonAdamW, `@torch.compile` helpers) | Supported | Detected by `_has_inner_compiled_fns`, and replayed per call through `_InnerFnReplayPlan`. |
| Lazily created optimizer state (AdamW's `exp_avg`, `step`) | Supported | `_enrich_unknown_slots` fills in the slot information after capture. |
| Cache file versioning | Experimental | `_CompiledFnProxy` caches carry `_COMPILED_FN_CACHE_SCHEMA` and recapture on a mismatch. Model and optimizer files have no schema number; the content hash and the staleness checks in SPEC_TORCH_GRAPH.md's "Cache layout" tell a codegen change from a user edit. |
| Standalone training scripts (`save_standalone_training`) | Supported | A self-contained script plus a state dump, for whole-step and inner-function optimizers (`test_standalone.py`). `python -m torch_graph install --verify N` runs N steps, prints the losses and writes `training_summary.json`. |
| `offload_saved` | Supported on CUDA, refused on CPU | On CPU, `capture_aten_graphs` raises `RuntimeError("offload_saved requires an available CUDA device")`. Dataclass-style outputs fall back to one real output with a warning (SPEC_TORCH_GRAPH.md, weakness 3). |
| Buffer mutation detection | Supported | `_find_changed_buffer_paths` snapshots buffers before the forward and reports what changed. The older `_find_mutated_buffer_paths` raises a `DeprecationWarning`. |

## IR, dumps, viewer and editing

| Surface | Status | Notes |
|---|---|---|
| `capture_to_ir_json` | Supported | Bundle schema v2: each section has a `fragments` array and a `num_fragments` count. A single-fragment capture also keeps the flat v1 keys; a multi-fragment capture omits them, so an old reader fails loudly. Backward fragments carry `corresponds_to_forward`. Covered by `test_ir_json_multi_fragment.py`. |
| `dump_grouped_tensors` H5 export | Supported | `which="both"` stores every root under `fw__` or `bw__` and records the namespace, so the viewer and KernelBox rendering read the right copy. Forward-only and backward-only dumps keep the flat layout, and older flat dumps stay readable. |
| `GraphVisualizer` HTML | Partial | For a multi-fragment capture, the cross-graph annotations (`backward_users`, `grad_of`, `optimizer_role`) cover only the first forward and backward fragment, and the visualizer logs one warning naming the fragment counts. Single-fragment captures are complete. |
| Embedded H5Web viewer and backward-only pages | Supported | The H5 data is embedded, so the page works offline. `primary_graph="backward"` keeps the backward graph's navigation. The viewer tests drive it in headless Chromium through Playwright. |
| H5 dumps for KernelBox | Supported | Non-contiguous layouts travel as a `torch_strides` attribute, and KernelBox rebuilds the layout ([TORCH_GRAPH_TO_KERNELBOX.md](TORCH_GRAPH_TO_KERNELBOX.md)). |
| `GraphEditor` | Experimental | `test_editor.py` covers `replace_op`, `replace_all_ops`, `remove_node`, `insert_after`, `insert_before`, `rewire`, `add_logging`, `compile` and `undo`. The production pipeline does not use it. |
| `condense_ir` | Supported | Covered by `test_condense_ir.py`. |
| `uniquify` | Supported | Covered by the `test_uniquify*.py` files. |
| Single-graph op dumps (`which="forward"` or `"backward"`) | Supported | |

## The `torch.compile` patch

| Surface | Status | Notes |
|---|---|---|
| `import torch_graph.auto_install` | Supported | Runs `patch()` on import, by design, for `python -m torch_graph install`. |
| `import torch_graph` | Supported | Patches nothing: it imports names lazily and does not touch `torch.compile` or `Optimizer.__init__`. |
| `from torch_graph import explain` | Supported | Does not patch. |
| `auto_install.unpatch()` | Supported | Restores the originals. |
| Importing `auto_install` indirectly | Partial | The patch then stays until `unpatch()`. Export code must never import `auto_install`. |

## CUDA reference kernels

| Surface | Status | Notes |
|---|---|---|
| The FP32 reference registry | Supported | `kernelbox.ref_kernels.registry`, importable as `torch_graph.cuda_ref_kernels.registry`, holds 241 ops, all real kernels. It needs the `kbox` extra. [REGISTRY_GATE.md](REGISTRY_GATE.md) describes how it is checked against eager aten. |
| The FP64 registry (`registry_f64.OPS_F64`) | Supported | 222 ops, checked by the FP64 gate at tightened tolerances. |
| The PTX, fast and bf16 tiers (`_registry_ptx`, `_registry_ptx_fast`, `_registry_ptx_bf16_safe`) | Experimental | Each builds its entries from the base registry and replaces the kernel source. None is part of the registry gate. |
| Standalone per-op `aten_*.py` files | Refused | Removed, because they drifted from the registry. `registry.py` is the only per-op reference source. |

## Platforms and tests

| Surface | Status | Notes |
|---|---|---|
| Linux with CUDA | Supported | The reference platform for the full suite, the GPU tests and the registry gate. |
| CPU-only Linux | Supported | The whole suite runs with a CPU torch wheel; GPU tests skip. It does not replace CUDA checks of kernels, numerics or performance. |
| macOS | Partial | The CPU suite runs, but treat CUDA and capture behaviour seen there with care ([TESTS.md](../TESTS.md)). There is no local CUDA. |
