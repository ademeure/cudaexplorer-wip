"""Tensor dumping from real workloads and comparison with exported aten
programs."""

from __future__ import annotations

import copy
import logging
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from torch.fx import GraphModule

from torch_graph._utils import materialize_tensor as _materialize_tensor, RecordingInterpreter as _RecordingInterpreter

logger = logging.getLogger(__name__)


@dataclass
class TensorComparison:
    """Result of comparing a single tensor."""

    name: str
    matches: bool
    max_abs_diff: float = 0.0
    mean_abs_diff: float = 0.0
    max_rel_diff: float = 0.0
    ref_shape: list[int] = field(default_factory=list)
    actual_shape: list[int] = field(default_factory=list)
    ref_dtype: str = ""
    actual_dtype: str = ""
    shape_mismatch: bool = False
    missing: bool = False

    def __repr__(self) -> str:
        if self.missing:
            return f"TensorComparison({self.name}, MISSING)"
        if self.shape_mismatch:
            return f"TensorComparison({self.name}, SHAPE MISMATCH: {self.ref_shape} vs {self.actual_shape})"
        status = "OK" if self.matches else "MISMATCH"
        return (
            f"TensorComparison({self.name}, {status}, "
            f"max_abs={self.max_abs_diff:.2e}, max_rel={self.max_rel_diff:.2e})"
        )


@dataclass
class DumpResult:
    """Result of dumping and comparing tensors."""

    reference_tensors: dict[str, torch.Tensor]
    actual_tensors: dict[str, torch.Tensor]
    comparisons: list[TensorComparison]
    kind: str = "forward"

    @property
    def all_match(self) -> bool:
        return all(c.matches for c in self.comparisons)

    @property
    def num_mismatches(self) -> int:
        return sum(1 for c in self.comparisons if not c.matches)

    def oneline(self) -> str:
        total = len(self.comparisons)
        ok = sum(1 for c in self.comparisons if c.matches)
        sym = "pass" if self.all_match else "FAIL"
        return f"{self.kind}: {ok}/{total} {sym}"

    def summary(self) -> str:
        total = len(self.comparisons)
        ok = sum(1 for c in self.comparisons if c.matches)
        fail = total - ok
        lines = [f"Tensor comparison ({self.kind}): {ok}/{total} passed, {fail} failed"]
        for c in self.comparisons:
            if not c.matches:
                lines.append(f"  FAIL: {c}")
        if self.all_match:
            lines.append("  All tensors match!")
        return "\n".join(lines)

    def report(self) -> str:
        buf = StringIO()
        buf.write(f"{'Name':<30} {'Status':<10} {'MaxAbs':>12} {'MeanAbs':>12} {'MaxRel':>12} {'Shape'}\n")
        buf.write("-" * 100 + "\n")
        for c in self.comparisons:
            status = "OK" if c.matches else "FAIL"
            if c.missing:
                status = "MISSING"
            elif c.shape_mismatch:
                status = "SHAPE"
            buf.write(
                f"{c.name:<30} {status:<10} "
                f"{c.max_abs_diff:>12.2e} {c.mean_abs_diff:>12.2e} {c.max_rel_diff:>12.2e} "
                f"{c.ref_shape}\n"
            )
        return buf.getvalue()


def _materialize_inputs(inputs: list[torch.Tensor]) -> list[torch.Tensor]:
    return [_materialize_tensor(t) if isinstance(t, torch.Tensor) else t for t in inputs]


def trace_all_intermediates(
    graph_module: GraphModule,
    *args,
) -> dict[str, torch.Tensor]:
    """Run a GraphModule node-by-node and record every intermediate tensor."""
    real_args = _materialize_inputs(list(args))
    interp = _RecordingInterpreter(graph_module)
    interp.run(*real_args)
    return interp.recorded


def _run_forward(
    graph_module: GraphModule,
    *args,
) -> tuple[dict[str, torch.Tensor], Any]:
    real_args = _materialize_inputs(list(args))
    interp = _RecordingInterpreter(graph_module)
    interp.run(*real_args)
    return interp.recorded, interp.final_output


def _compare_tensor_pair(
    name: str,
    ref: torch.Tensor,
    act: torch.Tensor,
    atol: float,
    rtol: float,
) -> TensorComparison:
    high_prec = ref.dtype in (torch.float64, torch.int64, torch.uint64) or act.dtype in (
        torch.float64, torch.int64, torch.uint64,
    )
    cmp_dtype = torch.float64 if high_prec else torch.float32
    ref_f = ref.to(dtype=cmp_dtype, device="cpu")
    act_f = act.to(dtype=cmp_dtype, device="cpu")

    if ref_f.numel() == 0:
        return TensorComparison(
            name=name, matches=True,
            ref_shape=list(ref.shape), actual_shape=list(act.shape),
            ref_dtype=str(ref.dtype), actual_dtype=str(act.dtype),
        )

    abs_diff = (ref_f - act_f).abs()
    max_abs = abs_diff.max().item()
    mean_abs = abs_diff.mean().item()

    denom = ref_f.abs().clamp(min=1e-12)
    max_rel = (abs_diff / denom).max().item()

    matches = torch.allclose(ref_f, act_f, atol=atol, rtol=rtol)

    return TensorComparison(
        name=name,
        matches=matches,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        max_rel_diff=max_rel,
        ref_shape=list(ref.shape),
        actual_shape=list(act.shape),
        ref_dtype=str(ref.dtype),
        actual_dtype=str(act.dtype),
    )


def compare_tensors(
    reference: dict[str, torch.Tensor],
    actual: dict[str, torch.Tensor],
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> list[TensorComparison]:
    """Compare two sets of named tensors element-wise."""
    comparisons = []

    for name, ref in sorted(reference.items()):
        if name not in actual:
            comparisons.append(TensorComparison(
                name=name, matches=False, missing=True,
                ref_shape=list(ref.shape), ref_dtype=str(ref.dtype),
            ))
            continue

        act = actual[name]

        if list(ref.shape) != list(act.shape):
            comparisons.append(TensorComparison(
                name=name, matches=False, shape_mismatch=True,
                ref_shape=list(ref.shape), actual_shape=list(act.shape),
                ref_dtype=str(ref.dtype), actual_dtype=str(act.dtype),
            ))
            continue

        comparisons.append(_compare_tensor_pair(name, ref, act, atol, rtol))

    return comparisons


def compute_tensor_stats(tensors: dict[str, torch.Tensor]) -> dict[str, dict]:
    """Compute per-tensor statistics, reducing on-device to avoid slow GPU->CPU transfers."""
    import math
    stats = {}
    for name, t in tensors.items():
        if not isinstance(t, torch.Tensor) or t.numel() == 0:
            continue
        is_float = t.is_floating_point()
        tf = t if t.dtype in (torch.float32, torch.float64) else t.float()
        n = t.numel()

        if n > 1:
            t_var, t_mean = torch.var_mean(tf)
        else:
            t_var = tf.new_zeros(())
            t_mean = tf.reshape(())

        t_min, t_max = torch.aminmax(tf)
        t_abs_mean = tf.abs().mean()
        t_n_zero = (tf == 0).sum()

        if is_float:
            t_has_nan = tf.isnan().any()
            t_has_inf = tf.isinf().any()

        if t.is_cuda:
            # GPU: batch all scalars into one transfer (avoids N sync roundtrips)
            if is_float:
                parts = [t_mean, t_var, t_min, t_max, t_abs_mean, t_n_zero.float(),
                         t_has_nan.float(), t_has_inf.float()]
            else:
                parts = [t_mean, t_var, t_min, t_max, t_abs_mean, t_n_zero.float()]
            vals = torch.stack(parts).cpu().tolist()
            s_mean, s_var, s_min, s_max, s_abs, n_zero = vals[:6]
            has_nan = bool(vals[6]) if is_float else False
            has_inf = bool(vals[7]) if is_float else False
        else:
            # CPU: direct .item() is faster than torch.stack allocation
            s_mean = t_mean.item()
            s_var = t_var.item()
            s_min = t_min.item()
            s_max = t_max.item()
            s_abs = t_abs_mean.item()
            n_zero = t_n_zero.item()
            has_nan = bool(t_has_nan) if is_float else False
            has_inf = bool(t_has_inf) if is_float else False

        stats[name] = {
            "numel": n, "shape": list(t.shape), "dtype": str(t.dtype),
            "mean": s_mean, "std": math.nan if math.isnan(s_var) else math.sqrt(max(0.0, s_var)),
            "min": s_min, "max": s_max,
            "pct_zero": (n_zero / n) * 100,
            "has_nan": has_nan, "has_inf": has_inf, "abs_mean": s_abs,
        }
    return stats


@contextmanager
def _recorded_capture(model, args, kwargs):
    from torch_graph.export import capture_aten_graphs

    kwargs = dict(kwargs, record_real_tensors=True)
    _, capture = capture_aten_graphs(model, *args, **kwargs)
    try:
        yield capture
    finally:
        capture.release_recordings()


def _recorded_inputs(capture, kind: str, index: int) -> list:
    prefix = "fw" if kind == "forward" else "bw"
    fragments = getattr(capture, f"per_frag_{prefix}_inputs")
    graphs = getattr(capture, f"{kind}_graphs")
    inputs = fragments[index] if index < len(fragments) else None
    if inputs is None and len(graphs) == 1:
        inputs = getattr(capture, f"{kind}_real_inputs")
    expected = sum(node.op == "placeholder" for node in graphs[index].graph_module.graph.nodes)
    if inputs is None or len(inputs) != expected:
        raise RuntimeError(f"Missing recorded {kind} inputs for fragment {index}")
    return list(inputs)


def _replay_recorded_fragment(capture, kind, index):
    inputs = _materialize_inputs(_recorded_inputs(capture, kind, index))
    gm = getattr(capture, f"{kind}_graphs")[index].graph_module
    offload = capture._per_frag_bw_offload
    if kind == "backward" and index < len(offload) and offload[index] is not None:
        from torch_graph.export import _offloaded_interpreter

        positions, device = offload[index]
        ids = {id(inputs[position]) for position in positions}
        interp = _offloaded_interpreter(_RecordingInterpreter, gm, ids, device)
    else:
        interp = _RecordingInterpreter(gm)
    interp.run(*inputs)
    return interp.recorded, interp.final_output


def dump_and_compare(
    model: nn.Module,
    *args,
    output_dir: str = ".",
    atol: float = 1e-5,
    rtol: float = 1e-4,
    run_backward: bool = True,
    loss_fn: Callable | None = None,
    save_tensors: bool = False,
    verbose: bool = True,
    **kwargs,
) -> list[DumpResult]:
    """Capture aten graphs, run with real tensors twice, verify reproducibility."""
    _CAPTURE_ONLY = {"dynamic", "record_real_tensors"}
    capture_only = {k: kwargs[k] for k in _CAPTURE_ONLY if k in kwargs}
    model_kwargs = {k: v for k, v in kwargs.items() if k not in _CAPTURE_ONLY}

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []

    if verbose:
        logger.info("Step 1: Capturing aten-level graphs...")

    with _recorded_capture(model, args, dict(
        capture_only, run_backward=run_backward, loss_fn=loss_fn, **model_kwargs,
    )) as capture:
        for fi, fg in enumerate(capture.forward_graphs):
            gm = fg.graph_module
            inputs = _recorded_inputs(capture, "forward", fi)
            n_nodes = len(list(gm.graph.nodes))
            suffix = f" (fragment {fi})" if len(capture.forward_graphs) > 1 else ""
            kind = f"forward_{fi}" if len(capture.forward_graphs) > 1 else "forward"
            if verbose:
                logger.info("  Forward graph%s: %d nodes, %d inputs", suffix, n_nodes, len(inputs))

            if verbose:
                logger.info("Step 2: Recording forward%s reference tensors (run 1)...", suffix)
            reference, forward_output_raw = _replay_recorded_fragment(capture, "forward", fi)
            if verbose:
                logger.info("  Recorded %d tensors", len(reference))

            if verbose:
                logger.info("Step 3: Re-running forward%s (run 2)...", suffix)
            actual, _ = _replay_recorded_fragment(capture, "forward", fi)
            if verbose:
                logger.info("  Recorded %d tensors", len(actual))

            if verbose:
                logger.info("Step 4: Comparing forward%s tensors...", suffix)
            comps = compare_tensors(reference, actual, atol=atol, rtol=rtol)
            fw_result = DumpResult(
                reference_tensors=reference,
                actual_tensors=actual,
                comparisons=comps,
                kind=kind,
            )
            results.append(fw_result)
            if verbose:
                logger.info(fw_result.summary())

            if save_tensors:
                torch.save(reference, str(out_dir / f"{kind}_reference.pt"))
                torch.save(actual, str(out_dir / f"{kind}_actual.pt"))

        if run_backward:
            for bi, bg in enumerate(capture.backward_graphs):
                gm_bw = bg.graph_module
                bw_inputs = _recorded_inputs(capture, "backward", bi)

                suffix = f" (fragment {bi})" if len(capture.backward_graphs) > 1 else ""
                kind = f"backward_{bi}" if len(capture.backward_graphs) > 1 else "backward"
                n_nodes = len(list(gm_bw.graph.nodes))
                if verbose:
                    logger.info("  Backward graph%s: %d nodes, %d inputs", suffix, n_nodes, len(bw_inputs))

                if verbose:
                    logger.info("Step 5: Recording backward%s reference tensors (run 1)...", suffix)
                bw_reference, _ = _replay_recorded_fragment(capture, "backward", bi)
                if verbose:
                    logger.info("  Recorded %d tensors", len(bw_reference))

                if verbose:
                    logger.info("Step 6: Re-running backward%s (run 2)...", suffix)
                bw_actual, _ = _replay_recorded_fragment(capture, "backward", bi)
                if verbose:
                    logger.info("  Recorded %d tensors", len(bw_actual))

                if verbose:
                    logger.info("Step 7: Comparing backward%s tensors...", suffix)
                bw_comps = compare_tensors(bw_reference, bw_actual, atol=atol, rtol=rtol)
                bw_result = DumpResult(
                    reference_tensors=bw_reference,
                    actual_tensors=bw_actual,
                    comparisons=bw_comps,
                    kind=kind,
                )
                results.append(bw_result)
                if verbose:
                    logger.info(bw_result.summary())

                if save_tensors:
                    torch.save(bw_reference, str(out_dir / f"{kind}_reference.pt"))
                    torch.save(bw_actual, str(out_dir / f"{kind}_actual.pt"))

        if not verbose:
            logger.info(" | ".join(r.oneline() for r in results))

        return results


def verify_against_model(
    model: nn.Module,
    *args,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    run_backward: bool = True,
    verbose: bool = True,
    **kwargs,
) -> dict[str, Any]:
    """Verify aten decomposition reproduces the model's output via aot_eager round-trip."""
    results: dict[str, Any] = {"forward": None, "backward": None}

    model_ref = copy.deepcopy(model)
    model_comp = copy.deepcopy(model)

    def _clone_args(args_in, need_grad):
        return tuple(
            a.detach().clone().requires_grad_(a.is_floating_point() and need_grad)
            if isinstance(a, torch.Tensor) else a for a in args_in
        )

    ref_args = _clone_args(args, run_backward)
    comp_args = _clone_args(args, run_backward)

    real_output = model_ref(*ref_args, **kwargs)

    torch.compiler.reset()
    _ai = sys.modules.get("torch_graph.auto_install")
    _real = getattr(_ai, "_real_torch_compile", None) if _ai is not None else None
    _compile = _real or torch.compile
    compiled_fn = _compile(model_comp, backend="aot_eager")
    compiled_output = compiled_fn(*comp_args, **kwargs)

    def _flat(out):
        if isinstance(out, torch.Tensor):
            return [out.detach()]
        if isinstance(out, (tuple, list)):
            return [x.detach() for x in out if isinstance(x, torch.Tensor)]
        return []

    ref_t, comp_t = _flat(real_output), _flat(compiled_output)
    fw_comparisons = [
        _compare_tensor_pair(f"output_{i}", ref_t[i], comp_t[i], atol, rtol)
        if tuple(ref_t[i].shape) == tuple(comp_t[i].shape)
        else TensorComparison(name=f"output_{i}", matches=False, shape_mismatch=True,
                              ref_shape=list(ref_t[i].shape), actual_shape=list(comp_t[i].shape))
        for i in range(min(len(ref_t), len(comp_t)))
    ]
    results["forward"] = fw_comparisons

    if verbose:
        n_ok = sum(c.matches for c in fw_comparisons)
        logger.info("Forward verification: %d/%d outputs match model", n_ok, len(fw_comparisons))
        for c in fw_comparisons:
            if not c.matches:
                logger.warning("  FAIL: %s", c)

    if run_backward:
        def _backward(out):
            if isinstance(out, torch.Tensor):
                out.sum().backward()
            elif isinstance(out, (tuple, list)):
                s = sum(x.sum() for x in out if isinstance(x, torch.Tensor) and x.is_floating_point())
                s.backward()

        _backward(real_output)
        _backward(compiled_output)

        bw_comparisons = []
        for (rn, rp), (_, cp) in zip(model_ref.named_parameters(), model_comp.named_parameters()):
            if rp.grad is not None and cp.grad is not None:
                bw_comparisons.append(_compare_tensor_pair(f"grad_{rn}", rp.grad.detach(), cp.grad.detach(), atol, rtol))
            elif rp.grad is None and cp.grad is None:
                pass
            else:
                bw_comparisons.append(TensorComparison(
                    name=f"grad_{rn}", matches=False, missing=True,
                    ref_shape=list(rp.shape), ref_dtype=str(rp.dtype)))

        results["backward"] = bw_comparisons

        if verbose:
            n_ok = sum(c.matches for c in bw_comparisons)
            logger.info("Backward verification: %d/%d gradients match autograd", n_ok, len(bw_comparisons))
            for c in bw_comparisons:
                if not c.matches:
                    logger.warning("  FAIL: %s", c)

    return results


def dump_model_tensors(
    model: nn.Module,
    *args,
    output_path: str = "tensor_dump.pt",
    run_backward: bool = False,
    loss_fn: Callable | None = None,
    **kwargs,
) -> dict[str, dict[str, torch.Tensor]]:
    """Convenience: run model, capture all aten-level intermediates, save to .pt."""
    with _recorded_capture(model, args, dict(
        kwargs, run_backward=run_backward, loss_fn=loss_fn,
    )) as capture:
        all_tensors = {}

        for fi, fg in enumerate(capture.forward_graphs):
            key = f"forward_{fi}" if len(capture.forward_graphs) > 1 else "forward"
            all_tensors[key], _ = _replay_recorded_fragment(capture, "forward", fi)

        if run_backward:
            for bi, bg in enumerate(capture.backward_graphs):
                key = f"backward_{bi}" if len(capture.backward_graphs) > 1 else "backward"
                all_tensors[key], _ = _replay_recorded_fragment(capture, "backward", bi)

        torch.save(all_tensors, output_path)
        for kind, tensors in all_tensors.items():
            logger.info("  %s: %d tensors", kind, len(tensors))
        logger.info("Saved to %s", output_path)
        return all_tensors
