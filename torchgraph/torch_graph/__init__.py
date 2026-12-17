"""torch_graph: extract, visualize, and edit PyTorch TorchDynamo/FX compilation graphs.

Importing ``torch_graph`` does not import torch. Top-level API symbols, and the
submodules main's eager import exposed (``torch_graph.export`` and the like),
load lazily on first attribute access. The custom-op registration tracker
(``torch_graph.custom_ops``) is installed when the capture and export modules
load, and by ``import torch_graph`` itself, at once when torch is already loaded
and otherwise right after torch is imported, as main's eager import did. Other runtime patching is opt-in via
``torch_graph.auto_install.patch()`` and ``torch_graph._workarounds.apply_all()``.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import threading
import types
from typing import TYPE_CHECKING

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "GraphCapture": ("torch_graph.capture", "GraphCapture"),
    "capture_graphs": ("torch_graph.capture", "capture_graphs"),
    "GraphInspector": ("torch_graph.inspector", "GraphInspector"),
    "GraphEditor": ("torch_graph.editor", "GraphEditor"),
    "GraphVisualizer": ("torch_graph.visualizer", "GraphVisualizer"),
    "capture_aten_graphs": ("torch_graph.export", "capture_aten_graphs"),
    "capture_optimizer_aten": ("torch_graph.export", "capture_optimizer_aten"),
    "export_aten_program": ("torch_graph.export", "export_aten_program"),
    "export_graph_to_python": ("torch_graph.export", "export_graph_to_python"),
    "save_step_data": ("torch_graph.export", "save_step_data"),
    "trace_tensors_from_graph": ("torch_graph.export", "trace_tensors_from_graph"),
    "extract_subgraph": ("torch_graph.export", "extract_subgraph"),
    "list_ops": ("torch_graph.export", "list_ops"),
    "AtenCapture": ("torch_graph.export", "AtenCapture"),
    "SourceTrace": ("torch_graph.export", "SourceTrace"),
    "capture_inductor_debug": ("torch_graph.triton", "capture_inductor_debug"),
    "capture_triton_kernels": ("torch_graph.triton", "capture_triton_kernels"),
    "enrich_capture_with_inductor_debug": ("torch_graph.triton", "enrich_capture_with_inductor_debug"),
    "attach_inductor_debug": ("torch_graph.triton", "attach_inductor_debug"),
    "save_triton_kernels": ("torch_graph.triton", "save_triton_kernels"),
    "build_kernel_node_map": ("torch_graph.triton", "build_kernel_node_map"),
    "TritonKernel": ("torch_graph.triton", "TritonKernel"),
    "TritonCapture": ("torch_graph.triton", "TritonCapture"),
    "KernelMapping": ("torch_graph.triton", "KernelMapping"),
    "dump_and_compare": ("torch_graph.tensor_dump", "dump_and_compare"),
    "dump_model_tensors": ("torch_graph.tensor_dump", "dump_model_tensors"),
    "trace_all_intermediates": ("torch_graph.tensor_dump", "trace_all_intermediates"),
    "compare_tensors": ("torch_graph.tensor_dump", "compare_tensors"),
    "compute_tensor_stats": ("torch_graph.tensor_dump", "compute_tensor_stats"),
    "verify_against_model": ("torch_graph.tensor_dump", "verify_against_model"),
    "DumpResult": ("torch_graph.tensor_dump", "DumpResult"),
    "TensorComparison": ("torch_graph.tensor_dump", "TensorComparison"),
    "dump_grouped_tensors": ("torch_graph.op_dump", "dump_grouped_tensors"),
    "dump_model_ops": ("torch_graph.op_dump", "dump_model_ops"),
    "extract_training_step": ("torch_graph.extract", "extract_training_step"),
    "extract_function": ("torch_graph.extract", "extract_function"),
    "load_recipe": ("torch_graph.extract", "load_recipe"),
    "capture_to_ir_json": ("torch_graph.ir_json", "capture_to_ir_json"),
    "graph_to_ir_json": ("torch_graph.ir_json", "graph_to_ir_json"),
    "ir_graph_to_python": ("torch_graph.ir_json", "ir_graph_to_python"),
    "save_ir_json": ("torch_graph.ir_json", "save_ir_json"),
    "explain": ("torch_graph.explain", "explain"),
    "ExplainResult": ("torch_graph.explain", "ExplainResult"),
}

# Submodules main's eager import bound as attributes (directly or through their own imports), so
# `torch_graph.export.export_aten_program` keeps working after a bare `import torch_graph`.
# auto_install stays out: importing it patches torch.compile, and main never bound it.
_LAZY_SUBMODULES = frozenset({
    "capture", "custom_ops", "editor", "export", "extract", "inspector", "internal_ir", "ir_json",
    "op_dump", "tensor_dump", "triton", "uniquify", "viewer_render", "visualizer",
})

if TYPE_CHECKING:
    from torch_graph.capture import GraphCapture, capture_graphs
    from torch_graph.editor import GraphEditor
    from torch_graph.explain import ExplainResult, explain
    from torch_graph.export import (
        AtenCapture,
        SourceTrace,
        capture_aten_graphs,
        capture_optimizer_aten,
        export_aten_program,
        export_graph_to_python,
        extract_subgraph,
        list_ops,
        save_step_data,
        trace_tensors_from_graph,
    )
    from torch_graph.extract import extract_function, extract_training_step, load_recipe
    from torch_graph.inspector import GraphInspector
    from torch_graph.ir_json import capture_to_ir_json, graph_to_ir_json, ir_graph_to_python, save_ir_json
    from torch_graph.op_dump import dump_grouped_tensors, dump_model_ops
    from torch_graph.tensor_dump import (
        DumpResult,
        TensorComparison,
        compare_tensors,
        compute_tensor_stats,
        dump_and_compare,
        dump_model_tensors,
        trace_all_intermediates,
        verify_against_model,
    )
    from torch_graph.triton import (
        KernelMapping,
        TritonCapture,
        TritonKernel,
        attach_inductor_debug,
        build_kernel_node_map,
        capture_inductor_debug,
        capture_triton_kernels,
        enrich_capture_with_inductor_debug,
        save_triton_kernels,
    )
    from torch_graph.visualizer import GraphVisualizer


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _LAZY_SUBMODULES)

__all__ = list(_LAZY_IMPORTS)


class _Package(types.ModuleType):
    """Keeps ``torch_graph.explain`` the function. Importing the ``torch_graph.explain`` submodule
    (directly, or through the lazy ``ExplainResult``) binds the module under that name here."""

    def __setattr__(self, name, value):
        if name == "explain" and isinstance(value, types.ModuleType):
            value = value.explain
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Package


class _TrackerAfterTorchLoader:
    """Runs torch's own loader, then installs the custom-op tracker once torch's module has
    executed. Attributes other than the two loader methods come from torch's loader."""

    def __init__(self, loader, hook):
        self.loader = loader
        self.hook = hook

    def __getattr__(self, name):
        if name in ("loader", "hook"):
            raise AttributeError(name)
        return getattr(self.loader, name)

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        # torch sees its own loader, so nothing after the import finds this wrapper.
        module.__loader__ = self.loader
        if getattr(module, "__spec__", None) is not None:
            module.__spec__.loader = self.loader
        self.loader.exec_module(module)
        self.hook.done = True  # only now: after a failed torch import, a retry still gets the tracker
        try:
            importlib.import_module("torch_graph.custom_ops")
        except Exception as exc:  # an import of torch that worked must not fail because of torch_graph
            # logging, not warnings: under -W error a warning would fail the torch import after all
            import logging
            logging.getLogger("torch_graph").warning(
                "torch_graph could not install its custom-op tracker: %r", exc)


class _InstallTrackerWhenTorchLoads:
    """A sys.meta_path finder for "torch". It lets the other finders find torch and wraps the
    loader, so the tracker is installed right after torch's module executes. It stays in place
    until then, because a probe such as importlib.util.find_spec("torch") throws its spec away,
    and afterwards it does nothing rather than leave sys.meta_path, which another thread may be
    walking. The per-thread `searching` flag stops the inner lookup from finding this finder again;
    it is per thread because a caller such as Jedi calls find_spec without the import lock."""

    torch_graph_tracker_hook = True
    done = False

    def __init__(self):
        self._local = threading.local()

    def find_spec(self, fullname, path=None, target=None):
        if (fullname != "torch" or self.done or fullname in sys.modules
                or getattr(self._local, "searching", False)):
            return None
        self._local.searching = True
        try:
            spec = _find_spec(fullname)
        finally:
            self._local.searching = False
        if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
            spec.loader = _TrackerAfterTorchLoader(spec.loader, self)
        return spec


_find_spec = importlib.util.find_spec  # bound once, so a test patching importlib.util cannot reach in


def _tracker_hook_waiting():
    return any(getattr(finder, "torch_graph_tracker_hook", False) and not getattr(finder, "done", False)
               for finder in sys.meta_path)


# Record custom ops registered from now on, as main's eager import did, without importing torch here.
if sys.modules.get("torch") is not None:
    importlib.import_module("torch_graph.custom_ops")
elif not _tracker_hook_waiting():
    sys.meta_path.insert(0, _InstallTrackerWhenTorchLoads())
