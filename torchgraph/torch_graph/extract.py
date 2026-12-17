"""Extraction of aten graphs from real training steps of any model, driven by a recipe module whose
setup() returns model, sample_args and optionally loss_fn, get_batch, optimizer."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

logger = logging.getLogger("torch_graph")

from torch_graph.custom_ops import track_custom_ops
from torch_graph.export import capture_aten_graphs, capture_optimizer_aten, export_aten_program, save_step_data, _build_primal_map
from torch_graph.tensor_dump import compute_tensor_stats
from torch_graph.visualizer import GraphVisualizer


def _generate_multi_frag_html(capture, output_dir, prefix, files):
    n_fw = len(capture.forward_graphs)
    n_bw = len(capture.backward_graphs)
    for fi, fg in enumerate(capture.forward_graphs):
        # backward_graphs[0] belongs to the LAST forward fragment; when the counts differ (a grad-free
        # fragment) the pairing is ambiguous, so annotate no backward rather than mis-pair.
        bw = capture.backward_graphs[n_fw - 1 - fi] if n_bw == n_fw else None
        frag_names = capture.per_frag_primal_names[fi] if fi < len(capture.per_frag_primal_names) else []
        frag_map = _build_primal_map(fg.graph_module, capture, frag_primal_names=frag_names)
        html_path = os.path.join(output_dir, f"{prefix}_frag{fi}_graph.html")
        GraphVisualizer(fg).save_html(
            html_path, f"{prefix} aten graph (fragment {fi})",
            source_map=capture.source_map,
            backward_source=bw,
            primal_map=frag_map,
        )
        files.append(html_path)
        logger.info("  Wrote: %s", html_path)


def _do_training_step(model, args, kw, loss_fn, optimizer, step_fn=None):
    output = model(*args, **kw)
    if loss_fn is not None:
        loss = loss_fn(output)
    elif isinstance(output, torch.Tensor):
        loss = output.sum()
    else:
        raise ValueError("Model output is not a scalar tensor and no loss_fn provided. "
                         "Pass loss_fn=callable(output)->scalar.")
    loss.backward()
    if step_fn is not None:
        step_fn()
    else:
        optimizer.step()
    if hasattr(optimizer, 'zero_grad'):
        optimizer.zero_grad(set_to_none=True)
    return loss.item()


def _capture_at_step(
    model, cap_args, cap_kw, loss_fn, optimizer, step_num, *,
    triton=False, record_real_tensors=True, record_filter=None,
    capture_optimizer=False, step_fn=None,
):
    """Returns (capture, loss). The optimizer is stepped inside the capture, so the model advances
    one step either way."""
    _t0 = time.time()
    logger.info("Capturing aten graphs at step %d …", step_num)
    output, capture = capture_aten_graphs(
        model, *cap_args,
        run_backward=True,
        loss_fn=loss_fn,
        record_real_tensors=record_real_tensors,
        record_filter=record_filter,
        triton=triton,
        **cap_kw,
    )
    _t_capture = time.time() - _t0

    if loss_fn is not None:
        loss_value = loss_fn(output).item()
    elif isinstance(output, torch.Tensor):
        loss_value = output.sum().item()
    else:
        loss_value = None

    n_fw_frags = len(capture.forward_graphs)
    n_bw_frags = len(capture.backward_graphs)
    if n_fw_frags > 1:
        logger.info("  Graph breaks: %d forward + %d backward fragments", n_fw_frags, n_bw_frags)
        for i, fg in enumerate(capture.forward_graphs):
            n = len(list(fg.graph_module.graph.nodes))
            logger.info("    FW fragment %d: %d nodes", i, n)
    else:
        fw = capture.forward_graphs[0]
        bw = capture.backward_graphs[0] if capture.backward_graphs else None
        fw_nodes = len(list(fw.graph_module.graph.nodes))
        bw_nodes = len(list(bw.graph_module.graph.nodes)) if bw else 0
        n_fw_int = len(capture.forward_intermediates or {})
        n_bw_int = len(capture.backward_intermediates or {})
        logger.info("  Forward:  %d nodes, %d intermediates recorded", fw_nodes, n_fw_int)
        logger.info("  Backward: %d nodes, %d intermediates recorded", bw_nodes, n_bw_int)

    logger.debug("  Capture time: %.1fs", _t_capture)
    if loss_value is not None:
        logger.info("  Loss at capture step: %.4f", loss_value)

    if capture_optimizer:
        param_order = [(n, p) for n, p in model.named_parameters()]
        pre_step_params = {n: p.data.clone().detach() for n, p in param_order}
        gradients = {}
        for n, p in param_order:
            if p.grad is not None:
                gradients[n] = p.grad.clone().detach()

        opt_state_before = {}
        if hasattr(optimizer, 'state'):
            for n, p in param_order:
                if p in optimizer.state:
                    s = optimizer.state[p]
                    opt_state_before[n] = {
                        k: v.clone().detach() if isinstance(v, torch.Tensor) else v
                        for k, v in s.items()
                    }

        param_set = {id(p): n for n, p in param_order}
        param_groups_info = []
        if hasattr(optimizer, 'param_groups'):
            for group in optimizer.param_groups:
                info = {k: v for k, v in group.items() if k != "params"}
                info["param_names"] = [param_set[id(p)] for p in group["params"]]
                param_groups_info.append(info)

        logger.info("  Extracting optimizer aten ops via torch.compile …")
        _t0 = time.time()
        opt_capture = capture_optimizer_aten(
            optimizer,
            record_real_tensors=record_real_tensors,
            param_name_map={id(p): n for n, p in param_order},
            step_fn=step_fn,
        )
        _t_opt = time.time() - _t0
        logger.debug("  Optimizer capture time: %.1fs", _t_opt)
        if hasattr(optimizer, 'zero_grad'):
            optimizer.zero_grad(set_to_none=True)

        post_step_params = {n: p.data.clone().detach() for n, p in param_order}
        n_changed = sum(
            1 for n in pre_step_params
            if not torch.equal(pre_step_params[n], post_step_params[n])
        )

        og = opt_capture.forward_graphs[0] if opt_capture.forward_graphs else None
        opt_nodes = len(list(og.graph_module.graph.nodes)) if og else 0

        capture.optimizer_data = {
            "class": type(optimizer).__name__,
            "param_groups": param_groups_info,
            "state_before": opt_state_before,
            "pre_step_params": pre_step_params,
            "gradients": gradients,
            "post_step_params": post_step_params,
        }
        capture.optimizer_capture = opt_capture
        logger.info("  Optimizer: %s, %d aten ops, %d/%d params changed",
                     type(optimizer).__name__, opt_nodes, n_changed, len(pre_step_params))
    else:
        # Still advance the optimizer to keep model state consistent
        if step_fn is not None:
            step_fn()
        else:
            optimizer.step()
        if hasattr(optimizer, 'zero_grad'):
            optimizer.zero_grad(set_to_none=True)

    return capture, loss_value


def _to_device(tensors, device):
    return tuple(
        t.to(device) if isinstance(t, torch.Tensor) else t for t in tensors
    )


def extract_training_step(
    model: nn.Module,
    sample_args: tuple,
    sample_kwargs: dict | None = None,
    loss_fn: Callable | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    warmup_steps: int = 0,
    steps: list[int] | None = None,
    get_batch: Callable[[int], tuple[tuple, dict]] | None = None,
    output_dir: str = "outputs",
    prefix: str = "model",
    max_intermediates_mb: float | None = None,
    storage_dtype: torch.dtype | None = None,
    device: str = "cpu",
    triton: bool = False,
    record_real_tensors: bool = True,
    record_filter: dict | None = None,
    capture_optimizer: bool = False,
    graph_only: bool = False,
    step_fn: Callable | None = None,
) -> dict[str, Any]:
    """Extract aten forward+backward graphs from real training steps (steps=[...] captures at each
    listed step). step_fn replaces the optimizer step for optimizers without
    param_groups/zero_grad."""
    sample_kwargs = sample_kwargs or {}

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    target_device = torch.device(device)

    if triton and not torch.cuda.is_available():
        raise RuntimeError("--triton requires CUDA but no GPU is available")

    model.to(target_device)
    sample_args = _to_device(sample_args, target_device)
    sample_kwargs = {k: v.to(target_device) if isinstance(v, torch.Tensor) else v
                     for k, v in sample_kwargs.items()}

    model.train()

    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    if steps is None:
        steps = [warmup_steps]
    sorted_steps = sorted(set(steps))
    multi = len(sorted_steps) > 1

    _orig_get_batch = get_batch
    if _orig_get_batch is not None and str(target_device) != "cpu":
        def get_batch(step):
            args, kw = _orig_get_batch(step)
            args = _to_device(args, target_device)
            kw = {k: v.to(target_device) if isinstance(v, torch.Tensor) else v
                  for k, v in kw.items()}
            return args, kw

    step_captures: dict[int, Any] = {}
    loss_values: dict[int, float | None] = {}
    current_step = 0

    for target_step in sorted_steps:
        n_train = target_step - current_step
        if n_train > 0:
            logger.info("Training %d step(s) to reach step %d …", n_train, target_step)
        for step in range(current_step, target_step):
            args, kw = get_batch(step) if get_batch else (sample_args, sample_kwargs)
            loss_val = _do_training_step(model, args, kw, loss_fn, optimizer, step_fn=step_fn)
            progress_every = max(1, n_train // 5)
            done = step - current_step + 1
            if done % progress_every == 0 or step == target_step - 1:
                logger.info("  step %d  loss=%.4f", step, loss_val)

        cap_args, cap_kw = get_batch(target_step) if get_batch else (sample_args, sample_kwargs)
        capture, loss_value = _capture_at_step(
            model, cap_args, cap_kw, loss_fn, optimizer, target_step,
            triton=triton,
            record_real_tensors=record_real_tensors,
            record_filter=record_filter,
            capture_optimizer=capture_optimizer,
            step_fn=step_fn,
        )
        step_captures[target_step] = capture
        loss_values[target_step] = loss_value
        current_step = target_step + 1

    os.makedirs(output_dir, exist_ok=True)
    files = []

    first_capture = step_captures[sorted_steps[0]]
    py_path = os.path.join(output_dir, f"{prefix}_aten.py")

    kernel_mapping = None
    if first_capture.triton_capture:
        from torch_graph.triton import build_kernel_node_map, save_triton_kernels
        kernel_mapping = build_kernel_node_map(first_capture, first_capture.triton_capture)
        logger.info("  %s", kernel_mapping.summary())
        saved_kernels = save_triton_kernels(
            first_capture.triton_capture, output_dir, prefix=f"{prefix}_"
        )
        files.extend(str(p) for p in saved_kernels)
        logger.info("  Saved %d Triton kernel files", len(saved_kernels))

    _save_kw = {}
    if max_intermediates_mb is not None:
        _save_kw["max_intermediates_mb"] = max_intermediates_mb
    if storage_dtype is not None:
        _save_kw["storage_dtype"] = storage_dtype
    # extract.py's aten files run directly (not through auto_install), so they need weight stubs.
    _export_kw = {"skip_weight_stubs": False}
    if kernel_mapping is not None:
        _export_kw["kernel_map"] = kernel_mapping.node_to_kernel

    _is_multi_frag = len(first_capture.forward_graphs) > 1

    _t0 = time.time()
    if graph_only:
        export_aten_program(first_capture, py_path, weights_path=os.devnull,
                            **_save_kw, **_export_kw)
        files.append(py_path)
        logger.info("  Wrote: %s", py_path)
    elif multi:
        export_aten_program(first_capture, py_path, available_steps=sorted_steps,
                            **_save_kw, **_export_kw)
        files.append(py_path)
        logger.info("  Wrote: %s", py_path)

        # Save GM pickles once with stable aten naming (graph is step-independent)
        gm_base = os.path.join(output_dir, f"{prefix}_aten")
        if _is_multi_frag:
            for _gi, _fg in enumerate(first_capture.forward_graphs):
                torch.save(_fg.graph_module, f"{gm_base}_gm_fw_{_gi}.pt")
            for _gi, _bg in enumerate(first_capture.backward_graphs):
                torch.save(_bg.graph_module, f"{gm_base}_gm_bw_{_gi}.pt")
        else:
            if first_capture.forward_graphs:
                torch.save(first_capture.forward_graphs[0].graph_module, f"{gm_base}_gm_fw.pt")
            if first_capture.backward_graphs:
                torch.save(first_capture.backward_graphs[0].graph_module, f"{gm_base}_gm_bw.pt")

        for step, cap in step_captures.items():
            pt_path = os.path.join(output_dir, f"{prefix}_step{step}.pt")
            if step != sorted_steps[0]:
                if cap.optimizer_capture:
                    cap.optimizer_capture.forward_real_inputs = None
                    cap.optimizer_capture.forward_real_output = None
            # Later step captures need first_capture's var-name remap for locals-based intermediate verify.
            cap._fw_var_name_remap = getattr(
                first_capture, "_fw_var_name_remap", None)
            cap._fw_extracted_nodes = getattr(
                first_capture, "_fw_extracted_nodes", None)
            save_step_data(cap, pt_path, save_gm=False, **_save_kw)
            files.append(pt_path)
            logger.info("  Wrote: %s", pt_path)
    else:
        export_aten_program(first_capture, py_path, **_save_kw, **_export_kw)
        files.append(py_path)
        pt_path = str(Path(py_path).with_suffix(".pt"))
        if os.path.exists(pt_path):
            files.append(pt_path)
        logger.info("  Wrote: %s", py_path)

    _t_export = time.time() - _t0
    logger.debug("  Export time: %.1fs", _t_export)

    if _is_multi_frag:
        _t0 = time.time()
        _generate_multi_frag_html(first_capture, output_dir, prefix, files)
        _t_html = time.time() - _t0
        logger.debug("  HTML time: %.1fs (%d fragments)", _t_html, len(first_capture.forward_graphs))
    else:
        fw = first_capture.forward_graphs[0]
        bw = first_capture.backward_graphs[0] if first_capture.backward_graphs else None
        html_path = os.path.join(output_dir, f"{prefix}_graph.html")

        _t0 = time.time()
        stats = compute_tensor_stats(first_capture.forward_intermediates) if first_capture.forward_intermediates else None
        bw_stats = compute_tensor_stats(first_capture.backward_intermediates) if first_capture.backward_intermediates else None
        _t_stats = time.time() - _t0
        n_fw_stats = len(first_capture.forward_intermediates or {})
        n_bw_stats = len(first_capture.backward_intermediates or {})
        logger.debug("  Stats time: %.1fs (%d FW + %d BW tensors)", _t_stats, n_fw_stats, n_bw_stats)

        vis_kw = {}
        if kernel_mapping is not None:
            from torch_graph.op_dump import _build_triton_call_map
            call_map = _build_triton_call_map(first_capture)
            vis_kw["kernel_map"] = call_map if call_map else kernel_mapping.node_to_kernel
            vis_kw["kernel_details"] = kernel_mapping.kernel_details

        primal_map = _build_primal_map(fw.graph_module, first_capture)

        _t0 = time.time()
        GraphVisualizer(fw).save_html(html_path, f"{prefix} aten graph", tensor_stats=stats,
                                       source_map=first_capture.source_map,
                                       backward_source=bw, bw_tensor_stats=bw_stats,
                                       primal_map=primal_map,
                                       **vis_kw)
        _t_html = time.time() - _t0
        files.append(html_path)
        logger.info("  Wrote: %s", html_path)
        logger.debug("  HTML time: %.1fs", _t_html)

    if multi:
        return {
            "captures": step_captures,
            "loss_values": loss_values,
            "files": files,
        }
    return {
        "capture": first_capture,
        "loss_value": loss_values[sorted_steps[0]],
        "files": files,
    }


def extract_function(
    fn: Callable,
    *args,
    run_backward: bool = False,
    loss_fn: Callable | None = None,
    output_dir: str = "outputs",
    prefix: str = "fn",
    max_intermediates_mb: float | None = None,
    storage_dtype: torch.dtype | None = None,
    device: str = "cpu",
    record_real_tensors: bool = True,
    record_filter: dict | None = None,
    param_names: dict[int, str] | None = None,
    **kwargs,
) -> dict[str, Any]:
    """Extract aten graphs from any callable (function, lambda, nn.Module, bound method), e.g. one
    layer of a model too large or too graph-broken to capture whole. param_names maps arg index
    to a header name. Returns {capture, output, files}."""
    target_device = torch.device(device)

    args = tuple(
        a.to(target_device) if isinstance(a, torch.Tensor) else a for a in args
    )
    kwargs = {
        k: v.to(target_device) if isinstance(v, torch.Tensor) else v
        for k, v in kwargs.items()
    }

    if isinstance(fn, nn.Module):
        fn.to(target_device)
    # Move closure tensors only temporarily: the cells are shared with the caller's frame, and moved
    # copies left there would sever data_ptr identity with optimizer/param references.
    _moved_cells: list[tuple[Any, torch.Tensor]] = []
    # Inside the try, so a .to() failing mid-loop (OOM) still restores the cells already rewritten.
    try:
        if not isinstance(fn, nn.Module) and getattr(fn, '__closure__', None):
            for cell in fn.__closure__:
                try:
                    obj = cell.cell_contents
                except ValueError:
                    continue
                if isinstance(obj, torch.Tensor):
                    moved = obj.to(target_device)
                    if moved is not obj:
                        _moved_cells.append((cell, obj))
                        cell.cell_contents = moved

        output, capture = capture_aten_graphs(
            fn, *args,
            run_backward=run_backward,
            loss_fn=loss_fn,
            record_real_tensors=record_real_tensors,
            record_filter=record_filter,
            **kwargs,
        )
    finally:
        for cell, original in _moved_cells:
            try:
                cell.cell_contents = original
            except Exception:
                pass

    if not capture.forward_graphs:
        raise RuntimeError(
            "No aten graphs captured. The function may use ops that "
            "torch.compile cannot trace (e.g. LSTM, data-dependent control flow)."
        )

    if param_names and not capture.primal_names:
        fw = capture.forward_graphs[0]
        placeholders = [n for n in fw.graph_module.graph.nodes if n.op == "placeholder"]
        names = []
        for i, ph in enumerate(placeholders):
            if i in param_names:
                names.append(param_names[i])
            else:
                names.append(None)
        capture.primal_names = names

    os.makedirs(output_dir, exist_ok=True)
    files = []

    _save_kw = {}
    if max_intermediates_mb is not None:
        _save_kw["max_intermediates_mb"] = max_intermediates_mb
    if storage_dtype is not None:
        _save_kw["storage_dtype"] = storage_dtype

    py_path = os.path.join(output_dir, f"{prefix}_aten.py")
    export_aten_program(capture, py_path, skip_weight_stubs=False, **_save_kw)
    files.append(py_path)
    pt_path = str(Path(py_path).with_suffix(".pt"))
    if os.path.exists(pt_path):
        files.append(pt_path)

    if len(capture.forward_graphs) > 1:
        _generate_multi_frag_html(capture, output_dir, prefix, files)
    else:
        fw = capture.forward_graphs[0]
        bw = capture.backward_graphs[0] if capture.backward_graphs else None
        html_path = os.path.join(output_dir, f"{prefix}_graph.html")
        stats = compute_tensor_stats(capture.forward_intermediates) if capture.forward_intermediates else None
        bw_stats = compute_tensor_stats(capture.backward_intermediates) if capture.backward_intermediates else None

        fn_primal_map = _build_primal_map(fw.graph_module, capture)
        GraphVisualizer(fw).save_html(
            html_path, f"{prefix} aten graph",
            tensor_stats=stats,
            source_map=capture.source_map,
            backward_source=bw,
            bw_tensor_stats=bw_stats,
            primal_map=fn_primal_map,
        )
        files.append(html_path)

    return {
        "capture": capture,
        "output": output,
        "files": files,
    }


def load_recipe(
    recipe_path: str,
    setup_fn: str = "setup",
    *,
    device: str | None = None,
) -> dict[str, Any]:
    """Import a recipe file and call its setup function (default setup; setup_fn selects another).
    setup() returns {model, sample_args, loss_fn?, get_batch?, optimizer?, step_fn?}."""
    import importlib.util

    path = Path(recipe_path).resolve()
    with track_custom_ops():
        spec = importlib.util.spec_from_file_location("_recipe", str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        if not hasattr(mod, setup_fn):
            raise AttributeError(
                f"Recipe {recipe_path} must define a {setup_fn}() function"
            )
        setup = getattr(mod, setup_fn)
        if device is not None:
            import inspect

            parameters = inspect.signature(setup).parameters
            device_parameter = parameters.get("device")
            accepts_device_keyword = (
                device_parameter is not None
                and device_parameter.kind in {
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                }
            )
            if accepts_device_keyword or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
            ):
                return setup(device=device)
        return setup()
