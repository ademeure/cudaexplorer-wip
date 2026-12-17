"""Capture forward/backward aten graphs and export them as standalone, editable Python."""

from __future__ import annotations

import contextlib
import copy
import logging
import os
import re
from io import StringIO
from pathlib import Path
from typing import Any, Callable

import torch
from torch.fx import GraphModule, Node

from torch_graph._capture_types import AtenCapture, AtenGraph, CaptureRecord, SourceTrace
from torch_graph._export_codegen import (
    _collect_triton_kernels,
    _emit_standard_header,
    export_graph_to_python,
    extract_subgraph,
    list_ops,
    trace_tensors_from_graph,
)
from torch_graph._export_data import (
    _capture_data_records,
    _save_capture_data,
    _write_mutation_meta_sidecar,
    save_step_data,
)
from torch_graph._export_harness import (
    _emit_basic_harness,
    _emit_fragment_harness,
    _emit_real_tensor_harness,
    _RULE,
    _section,
)
from torch_graph._export_naming import (
    _build_primal_map,
    _extract_source_traces_from_graph,
    _get_symbolic_dim_names,
    _graph_has_symbolic_shapes,
    _sanitize_primal_names,
)
from torch_graph._utils import (
    _CaptureScope,
    _drop_group_and_other_write,
    RecordingInterpreter as _RecordInterp,
    is_fake as _is_fake,
)
from torch_graph.custom_ops import (
    build_op_providers as _build_op_providers,
    find_custom_op_namespaces as _find_custom_op_namespaces,
    track_custom_ops as _track_custom_ops,
)
from torch_graph.internal_ir import tensor_to_constructor as _ir_tensor_to_constructor

__all__ = [
    "AtenCapture", "AtenGraph", "CaptureRecord", "SourceTrace",
    "capture_aten_graphs", "capture_optimizer_aten", "export_aten_program",
    "export_graph_to_python", "extract_subgraph", "list_ops", "save_step_data",
    "trace_tensors_from_graph",
]

logger = logging.getLogger(__name__)


def _real_compile_fn():
    """The un-patched torch.compile; never imports auto_install, whose import patches
    torch.compile."""
    import sys as _sys
    _ai = _sys.modules.get('torch_graph.auto_install')
    compiler = getattr(_ai, '_real_torch_compile', None) or torch.compile
    return getattr(compiler, '_torch_graph_original', None) or compiler


@contextlib.contextmanager
def _patch_flatten_parameters():
    with _CaptureScope() as scope:
        scope.patch(torch.nn.RNNBase, "flatten_parameters", lambda self: None)
        yield


@contextlib.contextmanager
def _patch_compiler_config(**overrides):
    """capture_scalar_outputs keeps Tensor.item() inside the graph (Reformer) instead of a graph
    break."""
    with _CaptureScope() as scope:
        supported = {k: v for k, v in overrides.items() if hasattr(torch.compiler.config, k)}
        if supported:
            scope.enter_context(torch.compiler.config.patch(supported))
        yield


def _clone_output(result):
    from torch.utils._pytree import tree_map_only
    cloned = tree_map_only(torch.Tensor, lambda t: t.clone().detach(), result)
    return tuple(cloned) if isinstance(result, list) else cloned


def _extend_list(lst: list, idx: int, value):
    while len(lst) <= idx:
        lst.append(None)
    lst[idx] = value


def _resolve_record_nodes(gm, record_filter, source_map, *, forward: bool):
    if not record_filter:
        return None
    if record_filter.get("inputs_only"):
        if forward:
            return {n.name for n in gm.graph.nodes if n.op == "placeholder"}
        return set()
    # Function-local: op_dump imports torch_graph.export at module level.
    from torch_graph.op_dump import select_nodes as _select_nodes
    return _select_nodes(gm, source_map=source_map, **record_filter)


def _make_input_snapshotter():
    # Cloning every lifted parameter doubles model memory (a 145 GiB DeepSeek-V4-Flash OOMed a
    # 268 GiB GPU). Above the limit keep a detached view, which drifts if the input mutates later.
    _limit = int(os.environ.get("TORCH_GRAPH_CLONE_LIMIT_BYTES",
                                256 * 1024 * 1024))
    _warned = [False]

    def _snap(a):
        if not isinstance(a, torch.Tensor):
            return a
        if _limit and a.numel() * a.element_size() > _limit:
            if not _warned[0]:
                _warned[0] = True
                logging.getLogger(__name__).warning(
                    "keeping inputs over TORCH_GRAPH_CLONE_LIMIT_BYTES (%d) as"
                    " views; they drift if mutated after capture. Set"
                    " TORCH_GRAPH_CLONE_LIMIT_BYTES=0 to always clone.", _limit)
            return a.detach()
        return a.clone().detach()

    return _snap


def _store_recorded_inputs(capture, kind, frag_idx, inputs):
    prefix = "forward" if kind == "fw" else "backward"
    if frag_idx is not None:
        records = capture._forward_records if kind == "fw" else capture._backward_records
        if frag_idx < len(records):
            records[frag_idx].inputs = inputs
    setattr(capture, f"{prefix}_real_inputs", inputs)
    if frag_idx is not None:
        _extend_list(getattr(capture, f"per_frag_{kind}_inputs"), frag_idx, inputs)


def _make_input_recording_runner(run, capture, kind, frag_idx):
    snap = _make_input_snapshotter()

    def recording(args):
        inputs = [snap(arg) for arg in args]
        result = run(args)
        _store_recorded_inputs(capture, kind, frag_idx, inputs)
        return result

    recording._boxed_call = True
    return recording


def _offloaded_interpreter(base, gm, offloaded_ids, device):
    class _LazyGPUInterp(base):
        """Moves offloaded CPU tensors back to the GPU at use, propagating the flag through views."""
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._moved_bytes = 0
            self._moved_count = 0
            self._offloaded_nodes: set = set()

        def run_node(self, n):
            if n.op == 'placeholder':
                val = super().run_node(n)
                if (isinstance(val, torch.Tensor)
                        and val.device.type == 'cpu'
                        and id(val) in offloaded_ids):
                    self._offloaded_nodes.add(n)
                return val

            has_offloaded_input = False
            for inp in n.all_input_nodes:
                if inp not in self.env:
                    continue
                if inp in self._offloaded_nodes:
                    has_offloaded_input = True
                    val = self.env[inp]
                    if isinstance(val, torch.Tensor) and val.device.type == 'cpu':
                        gpu_val = val.to(device)
                        self._moved_bytes += val.numel() * val.element_size()
                        self._moved_count += 1
                        self.env[inp] = gpu_val

            result = super().run_node(n)

            if (has_offloaded_input
                    and isinstance(result, torch.Tensor)
                    and result.device.type == 'cpu'):
                self._offloaded_nodes.add(n)

            return result

    return _LazyGPUInterp(gm)


def _make_recording_runner(gm, capture, kind, record_nodes, frag_idx=None):
    _snap = _make_input_snapshotter()

    def _recording(args):
        inputs = [_snap(a) for a in args]
        interp = _RecordInterp(gm, record_nodes=record_nodes)
        result = interp.run(*args)
        cloned = _clone_output(result)
        if frag_idx is not None:
            records = capture._forward_records if kind == "fw" else capture._backward_records
            if frag_idx < len(records):
                records[frag_idx].output = cloned
                records[frag_idx].intermediates = dict(interp.recorded)
        if frag_idx is not None:
            if kind == "fw":
                _extend_list(capture.per_frag_fw_output, frag_idx, cloned)
                _extend_list(capture.per_frag_fw_intermediates, frag_idx,
                             dict(interp.recorded))
            else:
                _extend_list(capture.per_frag_bw_output, frag_idx, cloned)
        if interp.record_skipped:
            capture.recording_skipped = sorted(
                set(getattr(capture, "recording_skipped", [])
                    ) | set(interp.record_skipped))
            logging.getLogger(__name__).warning(
                "TORCH_GRAPH_RECORD_LIMIT_BYTES dropped %d oversized values;"
                " names in capture.recording_skipped.",
                len(interp.record_skipped))
        _store_recorded_inputs(capture, kind, frag_idx, inputs)
        if kind == "fw":
            capture.forward_intermediates = dict(interp.recorded)
            capture.forward_real_output = cloned
        else:
            capture.backward_intermediates = dict(interp.recorded)
            capture.backward_real_output = cloned
        return result
    _recording._boxed_call = True
    return _recording


def _safe_deepcopy_gm(gm: GraphModule) -> GraphModule:
    """Under an active FakeTensorMode, deepcopy makes meta clones that set_ rejects, so copy with
    the dispatch modes off."""
    _in_fake_mode = False
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
        mode_stack = torch.utils._python_dispatch._get_current_dispatch_mode_stack()
        _in_fake_mode = any(isinstance(m, FakeTensorMode) for m in mode_stack)
    except Exception:
        pass

    if not _in_fake_mode:
        try:
            return copy.deepcopy(gm)
        except RuntimeError as e:
            if "set the storage" not in str(e) and "set_" not in str(e):
                raise

    from torch.utils._python_dispatch import _disable_current_modes
    with _disable_current_modes():
        return copy.deepcopy(gm)


def _safe_copy_inputs(example_inputs):
    """FakeTensor clones cost ~100x; these copies only feed shapes and codegen, so use torch.empty."""
    copies = []
    for inp in example_inputs:
        if isinstance(inp, torch.Tensor):
            shape = list(inp.shape)
            dtype = inp.dtype
            if _is_fake(inp) or (hasattr(inp, "device") and inp.device.type == "meta"):
                copies.append(torch.empty(shape, dtype=dtype))
            else:
                copies.append(inp.clone().detach())
        else:
            copies.append(inp)
    return copies


def _record_aten_graph(capture: "AtenCapture", gm: GraphModule, example_inputs, kind: str) -> AtenGraph:
    gm_copy = _safe_deepcopy_gm(gm)
    inputs_copy = _safe_copy_inputs(example_inputs)
    graph = AtenGraph(
        graph_module=gm_copy,
        example_inputs=inputs_copy,
        kind=kind,
        graph_id=capture._counter,
    )
    target = capture.backward_graphs if kind == "backward" else capture.forward_graphs
    target.append(graph)
    records = capture._backward_records if kind == "backward" else capture._forward_records
    records.append(CaptureRecord(graph))
    capture._counter += 1
    return graph


def _resolve_loss(output, loss_fn=None):
    if loss_fn is not None:
        return loss_fn(output)
    if isinstance(output, torch.Tensor):
        return output if output.ndim == 0 else output.sum()
    if isinstance(output, (tuple, list)):
        return output[0].sum()
    if hasattr(output, 'loss') and isinstance(getattr(output, 'loss', None), torch.Tensor):
        return output.loss
    for attr in ('logits', 'last_hidden_state'):
        val = getattr(output, attr, None)
        if isinstance(val, torch.Tensor):
            return val.sum()
    raise ValueError(
        f"Cannot derive loss from output of type {type(output).__name__}. "
        f"Pass a loss_fn or return a tensor/tuple."
    )


def _record_dynamic_scalar_sources(capture: AtenCapture, gm) -> None:
    """Leaves the names at None when dynamo gave no source attribution: absent is then not
    specialized."""
    try:
        phs = [n for n in gm.graph.nodes if n.op == 'placeholder']
        if not phs or not any(hasattr(p, '_dynamo_source') for p in phs):
            return
        names = getattr(capture, '_dynamic_scalar_arg_names', None)
        if names is None:
            names = set()
        for ph in phs:
            val = ph.meta.get('val', ph.meta.get('example_value'))
            if not isinstance(val, torch.SymInt):
                continue
            src = getattr(ph, '_dynamo_source', None)
            local_name = getattr(src, 'local_name', None)
            if isinstance(local_name, str) and type(src).__name__ == 'LocalSource':
                names.add(local_name)
        capture._dynamic_scalar_arg_names = names
    except Exception:
        capture._dynamic_scalar_arg_names = None


def _capture_aot_layout(record):
    from torch._guards import TracingContext
    context = TracingContext.try_get()
    meta = getattr(context, "fw_metadata", None)
    if meta is not None:
        record.mutated_input_indices = list(meta.mutated_inp_runtime_indices)
        record.num_user_outputs = meta.num_outputs
        record.n_prefix_outputs = meta.num_forward


def _capture_primal_slots(capture, gm, inputs, raw, user_order):
    phs = [n for n in gm.graph.nodes if n.op == "placeholder"]
    slots = []
    base_slots = set()
    for node in phs:
        desc = node.meta.get("desc")
        is_base = False
        while type(desc).__name__ in ("ViewBaseAOTInput", "SyntheticBaseAOTInput"):
            is_base = True
            desc = desc.base_of
        idx = getattr(desc, "idx", None)
        if (type(desc).__name__ != "PlainAOTInput"
                or not isinstance(idx, int) or not 0 <= idx < len(raw)):
            raise RuntimeError(f"Unknown AOT input descriptor for {node.name}: {desc!r}")
        slots.append(idx)
        if is_base:
            base_slots.add(idx)
    names = [raw[i][2][0] if i in base_slots else raw[i][0] for i in slots]
    capture.per_frag_primal_names.append(names)
    if not capture._primal_order_recorded:
        capture.primal_names = names
        capture._primal_order_recorded = True
    if user_order is not None:
        ordering = [user_order[i] for i in slots]
        capture._user_input_ordering = [v for v in ordering if v != "param"]
        lifted = getattr(capture, "_lifted_const_by_ptr", {})
        constants = {j: lifted[raw[i][1]] for j, i in enumerate(
            i for i in slots if user_order[i] != "param")
            if user_order[i] is None and raw[i][1] in lifted}
        if constants and not getattr(capture, "_lifted_const_values", None):
            capture._lifted_const_values = constants
    return names


def _make_offloading_runner(gm, record, offloaded_ids):
    if record.n_prefix_outputs is None:
        raise RuntimeError("Offload requires exact AOT forward output layout")
    output = next(n for n in gm.graph.nodes if n.op == "output").args[0]
    if not isinstance(output, (tuple, list)) or not 0 <= record.n_prefix_outputs <= len(output):
        raise RuntimeError("Invalid AOT forward output prefix")
    saved = {n for n in output[record.n_prefix_outputs:] if isinstance(n, Node)}
    saved.difference_update(n for n in output[:record.n_prefix_outputs]
                            if isinstance(n, Node))
    order = {n: i for i, n in enumerate(gm.graph.nodes)}
    after = {}
    for node in saved:
        users = [n for n in node.users if n.op != "output"]
        trigger = max(users, key=order.get) if users else node
        after.setdefault(trigger, []).append(node)

    class OffloadingInterpreter(torch.fx.Interpreter):
        def run_node(self, node):
            result = super().run_node(node)
            for saved_node in after.get(node, ()):
                value = self.env.get(saved_node)
                if (isinstance(value, torch.Tensor) and value.is_cuda
                        and value.numel() * value.element_size() >= 1024 * 1024):
                    cpu = value.to("cpu", non_blocking=True)
                    self.env[saved_node] = cpu
                    offloaded_ids.add(id(cpu))
            return result

    def run(args):
        offloaded_ids.clear()
        return OffloadingInterpreter(gm).run(*args)
    run._boxed_call = True
    return run


def capture_aten_graphs(
    model_or_fn: torch.nn.Module | Callable,
    *args,
    run_backward: bool = True,
    loss_fn: Callable | None = None,
    dynamic: bool = False,
    record_real_tensors: bool = False,
    record_filter: dict | None = None,
    triton: bool = False,
    use_inductor: bool = False,
    offload_saved: bool = False,
    **kwargs,
) -> tuple[Any, AtenCapture]:
    """Capture the actual ATen forward/backward execution and its input ABI."""
    from torch._functorch.aot_autograd import aot_module_simplified, make_boxed_func
    from torch_graph._aot_mutation import _collect_aot_mutated_input_indices

    if offload_saved and not torch.cuda.is_available():
        raise RuntimeError("offload_saved requires an available CUDA device")
    if offload_saved and use_inductor:
        raise RuntimeError("Native capture does not support saved-tensor offloading")
    capture = AtenCapture()
    is_module = isinstance(model_or_fn, torch.nn.Module)
    try:
        if is_module:
            params = list(model_or_fn.named_parameters())
            buffers = list(model_or_fn.named_buffers())
            capture.param_names = [n for n, _ in params]
            capture.buffer_names = [n for n, _ in buffers]
            capture.param_shapes = [list(v.shape) for _, v in params]
            capture.buffer_shapes = [list(v.shape) for _, v in buffers]
            capture.primal_names = [
                n for n, _ in model_or_fn.named_parameters(remove_duplicate=False)
            ] + [n for n, _ in model_or_fn.named_buffers(remove_duplicate=False)]
        processed = [
            a.detach().requires_grad_(True)
            if isinstance(a, torch.Tensor) and a.is_floating_point() and run_backward
            else a for a in args
        ]
        user_inputs = {
            a.data_ptr(): i for i, a in enumerate(processed)
            if isinstance(a, torch.Tensor)
        }
        if kwargs and is_module:
            from torch_graph.install import _extract_forward_arg_names
            names = _extract_forward_arg_names(model_or_fn.forward)
            user_inputs.update({
                v.data_ptr(): names.index(k) if k in names else len(processed)
                for k, v in kwargs.items() if isinstance(v, torch.Tensor)
            })
        capture._user_input_map = user_inputs

        def backend(gm, inputs):
            if not capture.source_map:
                capture.source_map = _extract_source_traces_from_graph(gm)
            _record_dynamic_scalar_sources(capture, gm)
            raw = []
            ordering = None
            if is_module:
                by_ptr = {}
                values = list(model_or_fn.named_parameters(remove_duplicate=False))
                values += list(model_or_fn.named_buffers(remove_duplicate=False))
                for name, value in values:
                    by_ptr.setdefault(value.data_ptr(), name)
                raw = [
                    (by_ptr.get(v.data_ptr()), v.data_ptr(),
                     (by_ptr.get(v._base.data_ptr()), v._base.data_ptr())
                     if v._base is not None else (by_ptr.get(v.data_ptr()), v.data_ptr()))
                    if isinstance(v, torch.Tensor) else (None, None, (None, None))
                    for v in inputs
                ]
                if user_inputs:
                    ordering = [
                        "param" if name is not None else user_inputs.get(ptr)
                        if ptr is not None else "symint" for name, ptr, _ in raw
                    ]
                    lifted = {}
                    for value, (name, ptr, _), position in zip(inputs, raw, ordering):
                        if name is None and ptr is not None and position is None:
                            lifted[ptr] = value.detach().clone()
                            logger.warning(
                                "Freezing lifted tensor absent from model parameters/"
                                "buffers and call arguments (shape=%s dtype=%s)",
                                list(value.shape), value.dtype,
                            )
                    capture._lifted_const_by_ptr = lifted
            else:
                capture._fn_input_ordering = [
                    user_inputs.get(v.data_ptr())
                    if isinstance(v, torch.Tensor) else None for v in inputs
                ]
            fw_index = None
            offloaded_ids = set()

            def compiler(graph, examples, kind):
                nonlocal fw_index
                _record_aten_graph(
                    capture, graph, examples,
                    kind="forward" if kind == "fw" else "backward",
                )
                records = capture._forward_records if kind == "fw" else capture._backward_records
                index = len(records) - 1
                record = records[index]
                if kind == "fw":
                    fw_index = index
                    record.forward_index = index
                    _capture_aot_layout(record)
                    if is_module:
                        record.primal_names = _capture_primal_slots(
                            capture, graph, examples, raw, ordering)
                    capture._num_mutations = (
                        len(record.mutated_input_indices)
                        if record.mutated_input_indices is not None else None
                    )
                    capture._num_real_outputs = record.num_user_outputs
                else:
                    record.forward_index = fw_index
                if offload_saved:
                    if kind == "fw":
                        run = _make_offloading_runner(graph, record, offloaded_ids)
                    else:
                        device = torch.cuda.current_device()
                        def run(boxed):
                            positions = [i for i, v in enumerate(boxed) if id(v) in offloaded_ids]
                            interp = _offloaded_interpreter(
                                torch.fx.Interpreter, graph, offloaded_ids, device)
                            result = interp.run(*boxed)
                            record.offloaded_positions = positions
                            record.offload_device = device
                            _extend_list(capture._per_frag_bw_offload, index, (positions, device))
                            return result
                        run._boxed_call = True
                    if record_real_tensors:
                        return _make_input_recording_runner(
                            run, capture, kind, index)
                    return run
                if record_real_tensors:
                    nodes = _resolve_record_nodes(
                        graph, record_filter, capture.source_map, forward=kind == "fw")
                    return _make_recording_runner(graph, capture, kind, nodes, frag_idx=index)
                return make_boxed_func(graph.forward)

            if not use_inductor:
                return aot_module_simplified(
                    gm, inputs,
                    fw_compiler=lambda g, x: compiler(g, x, "fw"),
                    bw_compiler=lambda g, x: compiler(g, x, "bw"),
                )
            from torch._inductor.compile_fx import compile_fx, compile_fx_inner
            import torch._functorch.config as aot_config
            flags = ("enable_autograd_cache", "enable_remote_autograd_cache")
            if not all(hasattr(aot_config, name) for name in flags):
                raise RuntimeError("Native capture requires AOT cache controls")
            def inner(graph, examples, **options):
                is_backward = options.get("is_backward", False)
                if type(is_backward) is not bool:
                    raise RuntimeError("Unknown native AOT graph phase")
                kind = "bw" if is_backward else "fw"
                compiler(graph, examples, kind)
                compiled = compile_fx_inner(graph, examples, **options)
                if record_real_tensors:
                    records = capture._backward_records if kind == "bw" else capture._forward_records
                    compiled.current_callable = _make_input_recording_runner(
                        compiled.current_callable, capture, kind, len(records) - 1)
                return compiled
            with _CaptureScope() as scope:
                scope.enter_context(aot_config.patch({name: False for name in flags}))
                return compile_fx(gm, inputs, inner_compile=inner)

        torch.compiler.reset()
        with _track_custom_ops(), _collect_aot_mutated_input_indices() as mutations:
            capture._aot_mutation_records = mutations
            with _patch_compiler_config(capture_scalar_outputs=True), _patch_flatten_parameters():
                compiled = _real_compile_fn()(model_or_fn, backend=backend, dynamic=dynamic)
                if run_backward:
                    output = compiled(*processed, **kwargs)
                else:
                    with torch.no_grad():
                        output = compiled(*processed, **kwargs)
        capture._aot_mutation_records = list(mutations)
        capture.forward_user_output = _clone_output(output)
        capture._compiled = compiled
        if run_backward and capture.forward_graphs:
            _resolve_loss(output, loss_fn).backward()
        if len(capture.forward_graphs) > 1:
            import warnings
            warnings.warn(
                f"torch.compile produced {len(capture.forward_graphs)} graph "
                "fragments (graph breaks). Using multi-fragment export.")
            capture.primal_names = []
            capture.forward_real_inputs = capture.backward_real_inputs = None
        if not capture.forward_graphs and is_module:
            import warnings
            warnings.warn(
                "torch.compile produced no graphs. "
                "Falling back to torch.export + aot_autograd.")
            torch.compiler.reset()
            try:
                output, capture = _fallback_export_capture(
                    model_or_fn, processed, kwargs, capture,
                    run_backward=run_backward, loss_fn=loss_fn,
                    backend=backend,
                )
            except Exception as error:
                raise RuntimeError(
                    "Both torch.compile and torch.export failed for this model. "
                    f"torch.export error: {error}") from error
        if not capture.forward_graphs:
            raise RuntimeError("Capture produced no ATen forward graph")
        if triton:
            _enrich_capture_with_inductor_debug(
                model_or_fn, capture, processed, kwargs,
                run_backward=run_backward, loss_fn=loss_fn,
            )
        return output, capture
    except BaseException:
        capture.release_recordings()
        raise


def _fallback_export_capture(
    model, processed_args, kwargs, capture, *, run_backward, loss_fn, backend,
):
    from torch_graph._aot_mutation import _collect_aot_mutated_input_indices

    export_args = tuple(
        a.detach() if isinstance(a, torch.Tensor) else a for a in processed_args)
    with _patch_flatten_parameters():
        exported = torch.export.export(model, export_args, kwargs or {})
    capture.primal_names = []
    with _collect_aot_mutated_input_indices() as mutations:
        capture._aot_mutation_records = mutations
        with _patch_compiler_config(capture_scalar_outputs=True):
            compiled = _real_compile_fn()(exported.module(), backend=backend)
            if run_backward:
                output = compiled(*processed_args, **kwargs)
            else:
                with torch.no_grad():
                    output = compiled(*processed_args, **kwargs)
    capture._aot_mutation_records = list(mutations)
    capture._compiled = compiled
    capture.forward_user_output = _clone_output(output)
    if run_backward:
        _resolve_loss(output, loss_fn).backward()
    return output, capture


def _enrich_capture_with_inductor_debug(model_or_fn, capture, args, kwargs,
                                        run_backward=False, loss_fn=None):
    from torch_graph.triton import enrich_capture_with_inductor_debug

    try:
        logger.info("  Running Inductor debug enrichment pass …")
        fw_tcap, bw_tcap = enrich_capture_with_inductor_debug(
            capture,
            model_or_fn, *args,
            run_backward=run_backward, loss_fn=loss_fn,
            **kwargs,
        )

        if fw_tcap is not None:
            triton_count = sum(1 for k in fw_tcap.kernels if k.kernel_type == "triton")
            extern_count = sum(1 for k in fw_tcap.kernels if k.kernel_type == "extern")
            logger.info(
                "  Kernel enrichment: %d Triton kernels + %d extern calls",
                triton_count, extern_count,
            )
        else:
            logger.warning("  No kernel enrichment captured (forward)")

        if bw_tcap is not None:
            triton_count = sum(1 for k in bw_tcap.kernels if k.kernel_type == "triton")
            extern_count = sum(1 for k in bw_tcap.kernels if k.kernel_type == "extern")
            logger.info(
                "  Kernel enrichment (backward): %d Triton kernels + %d extern calls",
                triton_count, extern_count,
            )
    except Exception as e:
        logger.warning(f"  Inductor debug enrichment failed: {e}")
        logger.debug("", exc_info=True)


def capture_optimizer_aten(
    optimizer,
    record_real_tensors: bool = False,
    param_name_map: dict[int, str] | None = None,
    step_fn: Callable | None = None,
) -> AtenCapture:
    """Capture aten-level graph of an optimizer step via torch.compile."""
    from torch._functorch.aot_autograd import aot_module_simplified

    capture = AtenCapture()

    def _tensor_sig(t: Any) -> tuple[int, tuple[int, ...], str, str] | None:
        if not isinstance(t, torch.Tensor):
            return None
        try:
            ptr = t.untyped_storage().data_ptr()
        except Exception:
            ptr = t.data_ptr()
        return (ptr, tuple(t.shape), str(t.dtype), str(t.device))

    def _build_optimizer_catalog() -> dict[tuple[int, tuple[int, ...], str, str], dict[str, Any]]:
        catalog: dict[tuple[int, tuple[int, ...], str, str], dict[str, Any]] = {}
        flat_idx = 0
        for group_idx, group in enumerate(optimizer.param_groups):
            for group_param_idx, param in enumerate(group["params"]):
                param_ref = (param_name_map or {}).get(
                    id(param),
                    f"group{group_idx}.param{group_param_idx}",
                )
                base = {
                    "param_name": param_ref,
                    "param_index": flat_idx,
                    "group_index": group_idx,
                    "group_param_index": group_param_idx,
                }

                sig = _tensor_sig(param)
                if sig is not None:
                    catalog[sig] = {**base, "role": "param"}

                if isinstance(param.grad, torch.Tensor):
                    sig = _tensor_sig(param.grad)
                    if sig is not None:
                        catalog[sig] = {**base, "role": "grad"}

                state = optimizer.state.get(param, {})
                for state_key, value in state.items():
                    sig = _tensor_sig(value)
                    if sig is not None:
                        catalog[sig] = {
                            **base,
                            "role": "state",
                            "state_key": str(state_key),
                        }
                flat_idx += 1
        return catalog

    optimizer_catalog = _build_optimizer_catalog() if hasattr(optimizer, 'param_groups') else {}

    def fw_compiler(gm: GraphModule, example_inputs):
        _record_aten_graph(capture, gm, example_inputs, kind="optimizer")

        ph_names = [n.name for n in gm.graph.nodes if n.op == "placeholder"]

        def _catalog_slots(args, _ph_names=ph_names) -> None:
            slot_info: list[dict[str, Any]] = []
            for slot_idx, inp in enumerate(args):
                info = optimizer_catalog.get(_tensor_sig(inp), {}).copy()
                if not info:
                    info = {"role": "unknown"}
                info["slot_index"] = slot_idx
                if slot_idx < len(_ph_names):
                    info["placeholder_name"] = _ph_names[slot_idx]
                slot_info.append(info)
            capture.optimizer_slot_info = [slot_info]
            capture._optimizer_input_ptrs = [
                a.data_ptr() if isinstance(a, torch.Tensor) else None
                for a in args
            ]

        if record_real_tensors:
            def _recording(args):
                _catalog_slots(args)
                capture.forward_real_inputs = [
                    a.clone().detach() if isinstance(a, torch.Tensor) else a
                    for a in args
                ]
                interp = _RecordInterp(gm)
                result = interp.run(*args)
                capture.forward_intermediates = dict(interp.recorded)
                capture.forward_real_output = _clone_output(result)
                return result
            _recording._boxed_call = True
            return _recording

        def _capturing_call(args):
            _catalog_slots(args)
            return gm.forward(*args)
        _capturing_call._boxed_call = True
        return _capturing_call

    def aot_backend(gm, inputs):
        return aot_module_simplified(gm, inputs, fw_compiler=fw_compiler)

    torch.compiler.reset()
    _step = step_fn if step_fn is not None else optimizer.step
    with _track_custom_ops(), _patch_compiler_config(capture_scalar_outputs=True):
        # A patched torch.compile returns a proxy that ignores backend= and
        # never calls fw_compiler, so the capture would be silently EMPTY.
        compiled_step = _real_compile_fn()(_step, backend=aot_backend)
        capture.step_result = compiled_step()

    return capture


_FW_BW_PAIRING_NOTE = (
    "EDITING A FORWARD OP REQUIRES EDITING ITS MATCHING BACKWARD OP, or the",
    "gradients silently disagree with the forward. Find it in BACKWARD PASS",
    "under the `# grad of <module>` header that matches the forward op's,",
    "in locals named after it (e.g. act_gelu -> grad_act_gelu_backward).",
)


def export_aten_program(
    capture: AtenCapture,
    output_path: str,
    *,
    skip_weight_stubs: bool = False,
    weights_path: str | os.PathLike | None = None,
    inline_threshold: int = 1000,
    include_test_harness: bool = True,
    named_intermediates: bool = True,
    available_steps: list[int] | None = None,
    max_intermediates_mb: float | None = None,
    storage_dtype: torch.dtype | None = None,
    kernel_map: dict[str, str] | None = None,
    skip_pt: bool = False,
    uniquify: bool = True,
    uniquify_depth: int = -1,
    uniquify_min_ops: int = 0,
    uniquify_strategy: str = "module",
    write_meta: bool = True,
) -> Path:
    """Export forward+backward (+optimizer) as a standalone, editable aten program with a verifying
    harness. skip_weight_stubs leaves out the module-level weight placeholders, for callers that
    pass live parameters. The file is code that runs when it is loaded, so it is left writable by
    its owner only, whatever the umask, as ssh does with its keys."""
    if weights_path is not None:
        # One str for the generated code: repr() of a Path writes PosixPath('...'), a NameError there.
        weights_path = os.fspath(weights_path)
    with _CaptureScope():
        out = Path(output_path)
        buf = StringIO()
        forward = _capture_data_records(capture)
        backward = _capture_data_records(capture, backward=True)
        n_frag = len(forward)
        multi_frag = n_frag > 1
        if multi_frag and skip_weight_stubs:
            raise NotImplementedError(
                "skip_weight_stubs=True is not supported for multi-fragment "
                "captures (len(capture.forward_graphs) > 1).")
        if multi_frag and weights_path is None:
            weights_path = str(out.with_suffix(".pt"))
        primal_map = {}
        has_symbolic_shapes = False
        dynamic_dims_comment = None
        if not multi_frag:
            if capture.forward_graphs:
                fg = capture.forward_graphs[0]
                primal_map = _build_primal_map(fg.graph_module, capture)

            has_symbolic_shapes = False
            dynamic_dims_comment = None
            if capture.forward_graphs and _graph_has_symbolic_shapes(capture.forward_graphs[0].graph_module):
                has_symbolic_shapes = True
                sym_dims = _get_symbolic_dim_names(capture.forward_graphs[0].graph_module)
                dynamic_dims_comment = f"Dynamic shapes: dimensions {', '.join(sym_dims)} are symbolic."
            elif capture.backward_graphs and _graph_has_symbolic_shapes(capture.backward_graphs[0].graph_module):
                has_symbolic_shapes = True
                sym_dims = _get_symbolic_dim_names(capture.backward_graphs[0].graph_module)
                dynamic_dims_comment = f"Dynamic shapes: dimensions {', '.join(sym_dims)} are symbolic."

        # Every graph is generated before weight serialization can concretize SymInts.
        unique_fn_defs = []
        unique_groups_out = []
        fw_codes, bw_codes, remaps = [], [], []
        for backward_pass, records, codes in (
                (False, forward, fw_codes), (True, backward, bw_codes)):
            for i, record in enumerate(records):
                if not multi_frag and i:
                    break
                name = "backward" if backward_pass else "forward"
                if multi_frag:
                    name += f"_{i}"
                options = {}
                if not backward_pass:
                    mapping = (_build_primal_map(record.graph.graph_module, capture,
                               frag_primal_names=record.primal_names)
                               if multi_frag else primal_map)
                    options.update(primal_map=mapping, _name_remap_out=(remap := {}),
                                   record_locals_hook=True, free_dead_locals=True)
                    if not multi_frag:
                        options.update(kernel_map=kernel_map, uniquify=uniquify,
                                       uniquify_depth=uniquify_depth,
                                       uniquify_min_ops=uniquify_min_ops,
                                       uniquify_strategy=uniquify_strategy,
                                       _unique_fn_defs=unique_fn_defs,
                                       _unique_groups=unique_groups_out)
                # Backward uniquification collides with names computed later at call sites.
                codes.append(export_graph_to_python(
                    record.graph.graph_module, fn_name=name,
                    inline_threshold=0 if multi_frag else inline_threshold,
                    annotate_sources=True, source_map=capture.source_map,
                    is_backward=backward_pass, named_intermediates=named_intermediates,
                    dynamic_dims_comment=None if multi_frag else dynamic_dims_comment,
                    **options))
                if not backward_pass:
                    remaps.append(remap)
        if multi_frag:
            capture._fw_var_name_remaps = remaps
        else:
            if remaps:
                capture._fw_var_name_remap = remaps[0]
                capture._fw_extracted_nodes = (
                    set().union(*(g.all_node_names for g in unique_groups_out))
                    if unique_groups_out else set())
        fw_code = fw_codes[0] if fw_codes else None
        bw_code = bw_codes[0] if bw_codes else None
        has_real = bool(forward) and forward[0].inputs is not None
        all_weights = {}
        needs_file = False
        if not multi_frag:
            if capture.forward_graphs:
                fg = capture.forward_graphs[0]
                placeholders = [n for n in fg.graph_module.graph.nodes if n.op == "placeholder"]

                if has_real and len(capture.forward_real_inputs) == len(placeholders):
                    for i, real_t in enumerate(capture.forward_real_inputs):
                        name = placeholders[i].name if i < len(placeholders) else f"input_{i}"
                        if isinstance(real_t, torch.Tensor):
                            all_weights[name] = real_t.detach()
                        elif not (hasattr(torch, "SymInt") and isinstance(real_t, torch.SymInt)):
                            all_weights[name] = real_t
                else:
                    for i, inp in enumerate(fg.example_inputs):
                        name = placeholders[i].name if i < len(placeholders) else f"input_{i}"
                        ph_val = placeholders[i].meta.get("val") if i < len(placeholders) else None
                        if isinstance(inp, torch.Tensor):
                            try:
                                all_weights[name] = inp.detach()
                            except RuntimeError:
                                try:
                                    all_weights[name] = torch.randn(inp.shape, dtype=inp.dtype, device=inp.device)
                                except RuntimeError as e:
                                    logger.warning("Failed to create synthetic input %s: %s", name, e)
                        elif ph_val is not None and not hasattr(ph_val, "shape"):
                            # SymInt placeholder: store concrete int for test harness
                            try:
                                from torch.fx.experimental.symbolic_shapes import is_concrete_int
                                all_weights[name] = int(inp) if is_concrete_int(inp) else int(ph_val)
                            except (ImportError, TypeError, ValueError):
                                all_weights[name] = 2  # fallback batch size

            needs_file = has_real or any(
                isinstance(t, torch.Tensor) and t.numel() > inline_threshold
                for t in all_weights.values()
                if isinstance(t, torch.Tensor)
            )
            if needs_file:
                inline_threshold = 0
                if skip_pt:
                    # Reference no weight file — all weights become inline
                    # placeholders that the caller replaces with live parameters.
                    needs_file = False
                if weights_path is None:
                    weights_path = str(out.with_suffix(".pt"))

        custom_namespaces = _find_custom_op_namespaces(capture)
        op_providers = _build_op_providers(custom_namespaces)
        graph_modules = [record.graph.graph_module for record in forward + backward]
        if not multi_frag:
            graph_modules = [records[0].graph.graph_module
                             for records in (forward, backward) if records]
        triton_kernels, needs_tma = (_collect_triton_kernels(*graph_modules)
                                   if graph_modules else ({}, False))
        if multi_frag:
            buf.write('"""Auto-generated aten-level PyTorch program (multi-fragment).\n\n'
                      f"This model produced {n_frag} graph fragments due to graph breaks.\n"
                      "Each fragment is exported as a separate function (forward_0, forward_1, etc.).\n\n"
                      "Operations use torch.ops.aten.* - the lowest-level PyTorch ops.\n"
                      '"""\n\n')
            _emit_standard_header(buf, op_providers=op_providers,
                                  triton_kernels=triton_kernels, needs_tma=needs_tma)
            buf.write("\n")

            # Multi-fragment functions take every input as a parameter; the harness loads them per fragment.
            buf.write(_RULE + f"# WEIGHTS / PARAMETERS ({n_frag} fragments)\n" + _RULE)
            buf.write(f"# Inputs for each fragment are stored in: {Path(weights_path).name}\n")
            buf.write("# Keys: _frag_{i}_fw_inputs, _frag_{i}_{placeholder_name}\n\n")

        else:

            buf.write('"""Auto-generated aten-level PyTorch program.\n\n'
                      "This file contains the COMPLETE computation graph decomposed into\n"
                      "low-level aten ops. You can edit ANY operation and rerun this file.\n\n"
                      "Operations use torch.ops.aten.* - the lowest-level PyTorch ops.\n"
                      "The backward pass (autograd) is also expressed as explicit aten ops.\n")

            if primal_map:
                buf.write("\nParameter mapping:\n")
                max_desc = max(len(d) for d in primal_map.values()) + 2
                for pname, desc in primal_map.items():
                    val = all_weights.get(pname)
                    shape_str = str(list(val.shape)) if val is not None and hasattr(val, "shape") else str(val)
                    buf.write(f"  {desc:{max_desc}s} {shape_str}\n")

            if available_steps and len(available_steps) > 1:
                buf.write(f"\nAvailable steps: {', '.join(str(s) for s in sorted(available_steps))}\n")
                buf.write("Usage: python <this_file> --step N\n")

            buf.write('"""\n\n')
            _emit_standard_header(buf, op_providers=op_providers,
                                  triton_kernels=triton_kernels, needs_tma=needs_tma)

            if available_steps and len(available_steps) > 1:
                steps_str = ", ".join(str(s) for s in sorted(available_steps))
                default_step = sorted(available_steps)[0]
                stem = Path(output_path).stem.replace("_aten", "")
                buf.write("\n")
                buf.write("import argparse as _argparse\n")
                buf.write('_parser = _argparse.ArgumentParser(description="Extracted aten program")\n')
                buf.write(f'_parser.add_argument("--step", type=int, default={default_step}, help="Training step (available: {steps_str})")\n')
                buf.write('_parser.add_argument("--data", type=str, default=None, help="Custom .pt data file")\n')
                buf.write("_args, _ = _parser.parse_known_args()\n")
                buf.write('_dir = os.path.dirname(os.path.abspath(__file__))\n')
                buf.write(f'_data_path = _args.data or os.path.join(_dir, "{stem}_step{{}}.pt".format(_args.step))\n')

            buf.write("\n")


            _section(buf, "WEIGHTS / PARAMETERS")

            if has_symbolic_shapes:
                buf.write("# Note: Graph has symbolic shapes. Example input shapes may vary.\n\n")

            if skip_weight_stubs:
                buf.write("# Weight stubs skipped (skip_weight_stubs=True).\n"
                          "# Parameters will be passed as function arguments at call time.\n"
                          "# Below are the expected shapes/dtypes for reference only.\n")
                for name, val in all_weights.items():
                    if isinstance(val, torch.Tensor):
                        buf.write(f"# {name}: shape={list(val.shape)}, dtype={val.dtype}\n")
                    elif isinstance(val, (int, float)):
                        buf.write(f"{name} = {val}  # symbolic dim\n")
                buf.write("\n\n")
            else:
                if needs_file:
                    if available_steps and len(available_steps) > 1:
                        buf.write('weights = torch.load(_data_path, weights_only=True, map_location=_device)\n\n')
                    else:
                        buf.write(f'weights = torch.load({weights_path!r}, weights_only=True, map_location=_device)\n\n')

                for name, val in all_weights.items():
                    if isinstance(val, torch.Tensor):
                        comment = primal_map.get(name, "")
                        line = _ir_tensor_to_constructor(val, name, inline_threshold, comment=comment)
                        if len(line) > 200 and val.numel() <= inline_threshold:
                            buf.write(f"# {name}: shape={list(val.shape)}, dtype={val.dtype}\n")
                        buf.write(f"{line}\n")
                    elif isinstance(val, (int, float)):
                        buf.write(f"{name} = {val}  # symbolic dim (concrete value for export)\n")
                if not needs_file:
                    buf.write("\n# Move to target device\n")
                    for name, val in all_weights.items():
                        if isinstance(val, torch.Tensor):
                            buf.write(f"{name} = {name}.to(_device)\n")
                buf.write("\n\n")

        if multi_frag:
            for backward_pass, codes in ((False, fw_codes), (True, bw_codes)):
                for i, code in enumerate(codes):
                    _section(buf, f"BACKWARD PASS — Fragment {i}" if backward_pass
                             else f"FORWARD PASS — Fragment {i} of {n_frag}")
                    buf.write(code + "\n\n")
        else:
            if unique_fn_defs:
                _section(buf, "SHARED LAYER FUNCTIONS",
                         "Repeated module groups extracted into reusable functions.",
                         "Edit once — changes apply to all instances.")
                for fn_def in unique_fn_defs:
                    buf.write(fn_def + "\n\n")

            if fw_code:
                pairing = ("", *_FW_BW_PAIRING_NOTE) if bw_code else ()
                _section(buf, "FORWARD PASS (aten ops)",
                         "Edit any operation below. The ops are pure aten - no autograd,",
                         "no module abstractions, just raw tensor operations.",
                         "",
                         "Source annotations show which part of the original PyTorch model",
                         "or function each op/group came from, with compact file:line notes",
                         "for source-only ops and section headers for module groups.",
                         "",
                         "The return value includes saved tensors needed for backward.",
                         *pairing)
                buf.write(fw_code + "\n\n")

            if bw_code:
                _section(buf, "BACKWARD PASS (aten ops - the autograd graph!)",
                         "This IS the autograd. Every gradient computation is an explicit",
                         "aten op, NOT re-derived from the forward above.",
                         "",
                         *_FW_BW_PAIRING_NOTE,
                         "",
                         "You can also edit the backward on its own:",
                         "  - Modify gradient computations",
                         "  - Add gradient clipping as raw ops",
                         "  - Implement custom gradient scaling",
                         "  - Skip gradient computation for specific parameters",
                         "",
                         "Source annotations show which FORWARD op each gradient group",
                         "corresponds to, using compact file:line notes or module headers.")
                buf.write(bw_code + "\n\n")

            if capture.optimizer_capture and capture.optimizer_capture.forward_graphs:
                og = capture.optimizer_capture.forward_graphs[0]
                opt_class = capture.optimizer_data.get("class", "Optimizer") if capture.optimizer_data else "Optimizer"
                _section(buf, f"OPTIMIZER STEP ({opt_class} - extracted aten ops)",
                         "These are the REAL aten ops that PyTorch executes during",
                         f"{opt_class}.step() — extracted via torch.compile, not inferred.",
                         "Ops include lerp (EMA update), addcdiv (Adam update), sqrt, etc.")
                opt_code = export_graph_to_python(
                    og.graph_module, fn_name="optimizer_step", inline_threshold=inline_threshold,
                    named_intermediates=named_intermediates, annotate_sources=False)
                buf.write(opt_code + "\n\n")

            if include_test_harness:
                _section(buf, "TEST HARNESS - Run this file to verify the exported graph")
                buf.write('if __name__ == "__main__":\n')
                buf.write('    import sys, os\n')
                buf.write('    print(f"Running exported aten program on {_device}...")\n\n')

                multi = available_steps and len(available_steps) > 1
                if multi:
                    buf.write('    print(f"Verifying step {_args.step} — {os.path.basename(_data_path)}")\n')
                    buf.write("    print()\n\n")

                if has_real:
                    pt_ref = "_data_path" if multi else None
                    _emit_real_tensor_harness(buf, capture, weights_path or str(out.with_suffix(".pt")), has_symbolic_shapes=has_symbolic_shapes, data_path_var=pt_ref)
                else:
                    _emit_basic_harness(buf, capture, has_symbolic_shapes=has_symbolic_shapes)

        if multi_frag and include_test_harness:
            _emit_fragment_harness(buf, capture, weights_path)
        content = buf.getvalue()
        if multi_frag:
            # Inline tensor constants must use _device to match inputs loaded from the .pt. The pattern
            # skips comment lines and never crosses a newline: a greedy match once emitted
            # "device=_device.to(_device)".
            content = re.sub(
                r'^((?![ \t]*#).*?)(= torch\.(?:tensor|randn|zeros|ones|empty|full)\([^)\n]*\))(?!\.to\()',
                r'\1\2.to(_device)',
                content,
                flags=re.MULTILINE,
            )
            content = re.sub(
                r"device=torch\.device\('[^']+'\)",
                "device=_device",
                content,
            )

        else:
            # _to_copy ops carry device=torch.device('cpu') from trace-time
            # concretization.  That is correct for a CPU model; a CUDA model must be
            # moved to CUDA before torch.compile.  Do NOT strip these annotations.

            # export_graph_to_python renamed primals inside the function bodies; the
            # harness still uses the raw FX names and must match.
            if primal_map:
                _fg_nodes = fg.graph_module.graph.nodes if capture.forward_graphs else []
                _ph_remap = _sanitize_primal_names(_fg_nodes, primal_map)
                # Protect dict keys, apply remap, restore dict keys
                for orig in _ph_remap:
                    content = content.replace(f'["{orig}"]', f'["__PHKEY_{orig}__"]')
                if _ph_remap:
                    sorted_names = sorted(_ph_remap.keys(), key=len, reverse=True)
                    pattern = re.compile(r'\b(' + '|'.join(re.escape(n) for n in sorted_names) + r')\b')
                    content = pattern.sub(lambda m: _ph_remap[m.group(0)], content)
                for orig in _ph_remap:
                    content = content.replace(f'["__PHKEY_{orig}__"]', f'["{orig}"]')
            else:
                # Fallback: shorten primals_N → pN for readability (keep .pt file keys unchanged)
                content = re.sub(r'weights\["primals_(\d+)"\]', r'weights["__PH_\1__"]', content)
                content = re.sub(r'\bprimals_(\d+)\b', r'p\1', content)
                content = re.sub(r'weights\["__PH_(\d+)__"\]', r'weights["primals_\1"]', content)

        out.write_text(content, encoding="utf-8")
        _drop_group_and_other_write(out)
        if not multi_frag and write_meta:
            _write_mutation_meta_sidecar(capture, out)
        if multi_frag:
            if weights_path not in ("/dev/null", os.devnull):
                _save_capture_data(capture, weights_path, multi_fragment=True,
                                   max_intermediates_mb=max_intermediates_mb,
                                   storage_dtype=storage_dtype)
        elif not skip_pt and weights_path not in ("/dev/null", os.devnull) and not (
                available_steps and len(available_steps) > 1):
            if needs_file or has_real:
                save_path = weights_path or str(out.with_suffix(".pt"))
                save_step_data(capture, save_path, save_gm=True,
                               max_intermediates_mb=max_intermediates_mb,
                               storage_dtype=storage_dtype)
        return out
