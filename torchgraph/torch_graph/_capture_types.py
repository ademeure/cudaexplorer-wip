"""The capture containers: AtenGraph, SourceTrace, CaptureRecord and AtenCapture."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch.fx import GraphModule


@dataclass
class AtenGraph:
    """A captured aten-level FX graph (forward or backward)."""

    graph_module: GraphModule
    example_inputs: list[torch.Tensor]
    kind: str  # "forward" or "backward"
    graph_id: int = 0

    @property
    def code(self) -> str:
        return self.graph_module.code

    @property
    def readable(self) -> str:
        return self.graph_module.print_readable(print_output=False)

    def __repr__(self) -> str:
        n_nodes = len(list(self.graph_module.graph.nodes))
        return f"AtenGraph(kind={self.kind}, nodes={n_nodes})"


@dataclass
class SourceTrace:
    """Source location for a group of aten ops."""
    file: str
    line: int
    code: str           # e.g. "x = F.relu(self.fc1(x))"
    fn_name: str
    module_path: str    # e.g. "self.fc1" (from nn_module_stack)
    module_type: str

    def short(self) -> str:
        return f"{self.file}:{self.line}  {self.code}"

    def __repr__(self) -> str:
        return f"SourceTrace({self.file}:{self.line} {self.code!r})"


@dataclass
class CaptureRecord:
    graph: AtenGraph
    primal_names: list[str | None] = field(default_factory=list)
    inputs: list | None = None
    output: Any = None
    intermediates: dict | None = None
    mutated_input_indices: list[int] | None = None
    num_user_outputs: int | None = None
    n_prefix_outputs: int | None = None
    forward_index: int | None = None
    offloaded_positions: list[int] = field(default_factory=list)
    offload_device: int | None = None


@dataclass
class AtenCapture:
    """Holds both forward and backward aten-level graphs."""

    forward_graphs: list[AtenGraph] = field(default_factory=list)
    backward_graphs: list[AtenGraph] = field(default_factory=list)
    param_names: list[str] = field(default_factory=list)
    buffer_names: list[str] = field(default_factory=list)
    param_shapes: list[list[int]] = field(default_factory=list)
    buffer_shapes: list[list[int]] = field(default_factory=list)
    primal_names: list[str] = field(default_factory=list)
    source_map: dict[str, SourceTrace] = field(default_factory=dict)
    _counter: int = 0
    _primal_order_recorded: bool = False

    _forward_records: list[CaptureRecord] = field(default_factory=list, init=False, repr=False)
    _backward_records: list[CaptureRecord] = field(default_factory=list, init=False, repr=False)

    # Real tensor recordings (populated when record_real_tensors=True)
    forward_real_inputs: list[torch.Tensor] | None = None
    forward_intermediates: dict[str, torch.Tensor] | None = None
    forward_real_output: Any = None
    forward_user_output: Any = None
    backward_real_inputs: list[torch.Tensor] | None = None
    backward_intermediates: dict[str, torch.Tensor] | None = None
    backward_real_output: Any = None

    # Per-fragment recordings (populated for multi-fragment / graph-break captures)
    per_frag_primal_names: list[list[str | None]] = field(default_factory=list)
    per_frag_fw_inputs: list[list | None] = field(default_factory=list)
    per_frag_fw_intermediates: list[dict | None] = field(default_factory=list)
    per_frag_fw_output: list[Any] = field(default_factory=list)
    per_frag_bw_inputs: list[list | None] = field(default_factory=list)
    per_frag_bw_output: list[Any] = field(default_factory=list)
    _per_frag_bw_offload: list[Any] = field(default_factory=list)

    # Optimizer snapshot (populated by extract_training_step)
    optimizer_data: dict[str, Any] | None = None
    optimizer_capture: "AtenCapture | None" = None
    optimizer_slot_info: list[list[dict[str, Any]]] = field(default_factory=list)

    # Inductor/Triton kernel enrichment; downstream code uses these names.
    triton_capture: Any = None
    backward_triton_capture: Any = None

    def _records(self, kind):
        forward = kind == "fw"
        records = self._forward_records if forward else self._backward_records
        graphs = self.forward_graphs if forward else self.backward_graphs
        if len(records) != len(graphs) or any(
            record.graph is not graph for record, graph in zip(records, graphs)
        ):
            return []
        prefix = "forward" if forward else "backward"
        for index, record in enumerate(records):
            if len(self.forward_graphs) == 1 and len(records) == 1:
                record.inputs = getattr(self, f"{prefix}_real_inputs")
                record.output = getattr(self, f"{prefix}_real_output")
                record.intermediates = getattr(self, f"{prefix}_intermediates")
                if forward:
                    record.primal_names = self.primal_names
            else:
                for name in ("inputs", "output"):
                    values = getattr(self, f"per_frag_{kind}_{name}")
                    setattr(record, name, values[index] if index < len(values) else None)
                if forward:
                    values = self.per_frag_fw_intermediates
                    record.intermediates = values[index] if index < len(values) else None
                    if index < len(self.per_frag_primal_names):
                        record.primal_names = self.per_frag_primal_names[index]
        return records

    @property
    def forward_records(self):
        return self._records("fw")

    @property
    def backward_records(self):
        return self._records("bw")

    def release_recordings(self) -> int:
        """Drop every recorded real tensor and return the bytes freed. ``del capture`` does not
        free them: dynamo/aot keep the compiled artifacts alive (13.2 GB on a DSV4-Flash Block)."""
        seen: set[int] = set()
        freed = 0

        def _drop(obj):
            nonlocal freed
            if isinstance(obj, torch.Tensor):
                try:
                    st = obj.untyped_storage()
                    if st.data_ptr() and st.data_ptr() not in seen:
                        seen.add(st.data_ptr())
                        freed += st.nbytes()
                except (RuntimeError, NotImplementedError):
                    pass
            elif isinstance(obj, dict):
                for v in obj.values():
                    _drop(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    _drop(v)

        scalars = ("forward_real_inputs", "forward_intermediates",
                   "forward_real_output", "forward_user_output",
                   "backward_real_inputs", "backward_intermediates",
                   "backward_real_output")
        lists = ("per_frag_fw_inputs", "per_frag_fw_intermediates",
                 "per_frag_fw_output", "per_frag_bw_inputs",
                 "per_frag_bw_output", "_per_frag_bw_offload")
        for name in scalars:
            _drop(getattr(self, name, None))
            setattr(self, name, None)
        for name in lists:
            _drop(getattr(self, name, None))
            setattr(self, name, [])
        for record in self._forward_records + self._backward_records:
            _drop(record.inputs)
            _drop(record.output)
            _drop(record.intermediates)
            record.inputs = record.output = record.intermediates = None
        _drop(getattr(self, "_lifted_const_by_ptr", None))
        self._lifted_const_by_ptr = {}
        if self.optimizer_capture is not None:
            freed += self.optimizer_capture.release_recordings()
        return freed

    @property
    def forward_kernel_capture(self) -> Any:
        """Forward kernel/debug enrichment attached to this capture."""
        return self.triton_capture

    @forward_kernel_capture.setter
    def forward_kernel_capture(self, value: Any) -> None:
        self.triton_capture = value

    @property
    def backward_kernel_capture(self) -> Any:
        """Backward kernel/debug enrichment attached to this capture."""
        return self.backward_triton_capture

    @backward_kernel_capture.setter
    def backward_kernel_capture(self, value: Any) -> None:
        self.backward_triton_capture = value

    def attach_kernel_enrichment(
        self,
        forward_capture: Any | None,
        backward_capture: Any | None = None,
    ) -> None:
        """Attach kernel/debug enrichment produced by an Inductor pass."""
        self.forward_kernel_capture = forward_capture
        self.backward_kernel_capture = backward_capture

    def summary(self) -> str:
        lines = [f"Captured {len(self.forward_graphs)} forward + "
                 f"{len(self.backward_graphs)} backward graph(s):"]
        for g in self.forward_graphs:
            n = len(list(g.graph_module.graph.nodes))
            lines.append(f"  [FW {g.graph_id}] {n} nodes")
        for g in self.backward_graphs:
            n = len(list(g.graph_module.graph.nodes))
            lines.append(f"  [BW {g.graph_id}] {n} nodes")
        return "\n".join(lines)
