"""The exported program's .pt reference data and .meta mutation sidecar."""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from torch_graph._capture_types import AtenCapture
from torch_graph._tensor_compare import bitwise_equal as _bitwise_equal
from torch_graph._utils import is_fake as _is_fake, materialize_tensor as _materialize_tensor

logger = logging.getLogger("torch_graph.export")


def _to_storage_dtype(t: torch.Tensor, dtype: torch.dtype | None) -> torch.Tensor:
    if dtype is None or not t.dtype.is_floating_point:
        return t
    return t.to(dtype)


def _store_tensor(t, storage_dtype: torch.dtype | None):
    if isinstance(t, torch.Tensor):
        return _to_storage_dtype(t.detach(), storage_dtype)
    return t


def _store_output_list(x, storage_dtype: torch.dtype | None):
    if isinstance(x, (tuple, list)):
        return [_store_tensor(t, storage_dtype) for t in x]
    if isinstance(x, torch.Tensor):
        return [_store_tensor(x, storage_dtype)]
    return None


def _capped_intermediates(
    intermediates: dict[str, torch.Tensor],
    max_bytes: int | None,
    storage_dtype: torch.dtype | None,
) -> tuple[dict[str, torch.Tensor], int, int]:
    total = len(intermediates)
    if max_bytes is None:
        out = {
            k: _to_storage_dtype(v.detach(), storage_dtype)
            for k, v in intermediates.items()
        }
        return out, total, total

    out: dict[str, torch.Tensor] = {}
    cum = 0
    for k, v in intermediates.items():
        t = _to_storage_dtype(v.detach(), storage_dtype)
        nbytes = t.nelement() * t.element_size()
        if cum + nbytes > max_bytes:
            break
        out[k] = t
        cum += nbytes
    return out, len(out), total


def _warn_synthetic_inputs(n_fake: int, where: str) -> None:
    if n_fake:
        logger.warning(
            "%d input tensor(s) had no recorded values (captured without "
            "record_real_tensors=True); %s holds random stand-ins of the "
            "right shape and dtype", n_fake, where)


def _capture_data_records(capture, *, backward=False):
    records = getattr(capture, "backward_records" if backward else "forward_records", None)
    if records:
        return records
    from types import SimpleNamespace
    multi = len(capture.forward_graphs) > 1
    graphs = capture.backward_graphs if backward else capture.forward_graphs
    prefix = "bw" if backward else "fw"
    singular = "backward" if backward else "forward"
    records = []
    for i, graph in enumerate(graphs):
        def value(suffix, default=None):
            if multi:
                values = getattr(capture, f"per_frag_{prefix}_{suffix}", ())
                return values[i] if i < len(values) else default
            field = {"inputs": "real_inputs", "output": "real_output"}.get(suffix, suffix)
            return getattr(capture, f"{singular}_{field}", default)
        names = capture.per_frag_primal_names
        records.append(SimpleNamespace(
            graph=graph, inputs=value("inputs"), output=value("output"),
            intermediates=value("intermediates"),
            primal_names=(names[i] if i < len(names) else []),
            n_prefix_outputs=None, forward_index=None))
    return records


def _save_capture_data(capture, pt_path, *, multi_fragment, save_gm=True,
                       max_intermediates_mb=None, storage_dtype=None):
    fw = _capture_data_records(capture)
    bw = _capture_data_records(capture, backward=True)
    data, meta = {}, {}
    if storage_dtype is not None:
        meta["storage_dtype"] = str(storage_dtype).replace("torch.", "")
    max_bytes = None
    if multi_fragment:
        meta["n_fragments"] = len(fw)
        if capture.per_frag_primal_names:
            meta["per_frag_primal_names"] = [record.primal_names for record in fw]
    elif max_intermediates_mb is not None:
        max_bytes = int(max_intermediates_mb * 1024 * 1024)
        meta["max_intermediates_mb"] = max_intermediates_mb

    def store(value):
        return _store_tensor(value, storage_dtype)

    has_real = bool(fw) and fw[0].inputs is not None
    fake_inputs = 0
    for backward, records in ((False, fw), (True, bw)):
        for i, record in enumerate(records):
            if not multi_fragment and i:
                break
            prefix = f"_frag_{i}_{'bw' if backward else 'fw'}" if multi_fragment else (
                "_backward" if backward else "_forward")
            inputs = record.inputs
            if not backward:
                placeholders = [n for n in record.graph.graph_module.graph.nodes
                                if n.op == "placeholder"]
                real = (bool(inputs) if multi_fragment else inputs is not None)
                if real and len(inputs) == len(placeholders):
                    tensors = inputs
                else:
                    tensors = record.graph.example_inputs
                for j, tensor in enumerate(tensors):
                    if not isinstance(tensor, torch.Tensor):
                        continue
                    name = placeholders[j].name if j < len(placeholders) else f"input_{j}"
                    key = f"_frag_{i}_{name}" if multi_fragment else name
                    if real and len(inputs) == len(placeholders):
                        data[key] = store(tensor)
                    else:
                        fake_inputs += _is_fake(tensor)
                        data[key] = _to_storage_dtype(
                            _materialize_tensor(tensor, warn_fake=False).cpu(), storage_dtype)
            if inputs and (multi_fragment or (backward and has_real)):
                data[prefix + "_inputs"] = [store(tensor) for tensor in inputs]
            if multi_fragment or has_real:
                output = _store_output_list(record.output, storage_dtype)
                if output is not None:
                    data[prefix + "_output"] = output
                intermediates = record.intermediates
                if intermediates and not (multi_fragment and backward):
                    if multi_fragment:
                        data[prefix + "_intermediates"] = {
                            name: store(value) for name, value in intermediates.items()
                            if isinstance(value, torch.Tensor)}
                    else:
                        if not backward:
                            extracted = getattr(capture, "_fw_extracted_nodes", None) or set()
                            filtered = {k: v for k, v in intermediates.items() if k not in extracted}
                            if len(filtered) < len(intermediates):
                                meta["fw_intermediates_extracted"] = len(intermediates) - len(filtered)
                            intermediates = filtered
                        budget = max_bytes
                        if backward and max_bytes is not None:
                            saved_fw = data.get("_forward_intermediates")
                            budget = (max(0, max_bytes - sum(
                                t.nelement() * t.element_size() for t in saved_fw.values()))
                                if saved_fw is not None else None)
                        capped, saved, total = _capped_intermediates(
                            intermediates, budget, storage_dtype)
                        data[prefix + "_intermediates"] = capped
                        if saved < total:
                            meta[f"{'bw' if backward else 'fw'}_intermediates_saved"] = saved
                            meta[f"{'bw' if backward else 'fw'}_intermediates_total"] = total
                    if not backward:
                        remaps = getattr(capture, "_fw_var_name_remaps", ()) if multi_fragment else ()
                        remap = (remaps[i] if i < len(remaps) else None) if multi_fragment else (
                            getattr(capture, "_fw_var_name_remap", None))
                        if remap:
                            key = f"frag_{i}_var_name_remap" if multi_fragment else "var_name_remap"
                            meta[key] = {k: v for k, v in remap.items()
                                         if k in data[prefix + "_intermediates"]}
            if backward and inputs and (multi_fragment or has_real):
                fi = record.forward_index
                if fi is not None:
                    if not 0 <= fi < len(fw):
                        raise RuntimeError("Backward recording names an absent forward graph")
                    prefix_count = fw[fi].n_prefix_outputs
                    if prefix_count is not None:
                        if multi_fragment:
                            meta[f"bw_{i}_fw_idx"] = fi
                            meta[f"bw_{i}_num_user_outputs"] = prefix_count
                        else:
                            meta["num_user_outputs"] = prefix_count

    if multi_fragment:
        buffers = set(capture.buffer_names or [])
        meta["frag_input_links"] = [[
            _find_frag_input_link(capture, i, tensor)
            if isinstance(tensor, torch.Tensor) and (
                j >= len(record.primal_names) or record.primal_names[j] is None
                or record.primal_names[j] in buffers) else None
            for j, tensor in enumerate(record.inputs or [])]
            for i, record in enumerate(fw)]
    elif max_intermediates_mb is None:
        if capture.optimizer_data is not None:
            data["_optimizer"] = capture.optimizer_data
        optimizer = capture.optimizer_capture
        if optimizer:
            optimizer_records = _capture_data_records(optimizer)
            if optimizer_records:
                record = optimizer_records[0]
                if record.inputs:
                    data["_optimizer_inputs"] = [store(t) for t in record.inputs]
                output = _store_output_list(record.output, storage_dtype)
                if output is not None:
                    data["_optimizer_output"] = output
                if record.intermediates:
                    data["_optimizer_intermediates"] = {
                        k: store(v) for k, v in record.intermediates.items()}

    if save_gm:
        pt = Path(pt_path)
        for label, records in (("fw", fw), ("bw", bw)):
            for i, record in enumerate(records):
                if not multi_fragment and i:
                    break
                path = (f"{pt.with_suffix('')}_gm_{label}_{i}.pt" if multi_fragment else
                        str(pt.with_stem(pt.stem + f"_gm_{label}")))
                if multi_fragment:
                    torch.save(record.graph.graph_module, path)
                else:
                    try:
                        torch.save(record.graph.graph_module, path)
                    except Exception as exc:
                        logger.warning("Could not save %s GraphModule pickle: %s",
                                       "forward" if label == "fw" else "backward", exc)
    _warn_synthetic_inputs(fake_inputs, pt_path)
    if meta:
        data["_meta"] = meta
    torch.save(data, pt_path)


def save_step_data(capture: AtenCapture, pt_path: str, save_gm: bool = True,
                   max_intermediates_mb: float | None = None,
                   storage_dtype: torch.dtype | None = None) -> None:
    """Save one step's weights, recordings, optimizer data and optional GM pickles."""
    _save_capture_data(capture, pt_path, multi_fragment=False, save_gm=save_gm,
                       max_intermediates_mb=max_intermediates_mb, storage_dtype=storage_dtype)


def _write_mutation_meta_sidecar(capture: AtenCapture, out: Path) -> None:
    """Write the ``.meta`` mutation layout install_from_file needs. An unprovable layout omits the
    keys so install refuses; never fails the export."""
    import hashlib
    import json

    try:
        if not capture.forward_graphs:
            return
        fg_gm = capture.forward_graphs[0].graph_module
        bg_gm = (capture.backward_graphs[0].graph_module
                 if capture.backward_graphs else None)
        from torch_graph._aot_mutation import (
            _compute_num_mutations,
            _exact_aot_mutation_count,
            _exact_mutated_buffer_paths,
        )
        owned = getattr(capture, 'forward_records', ())
        record = owned[0] if owned else None
        primal_names = list(record.primal_names if record else capture.primal_names or [])
        records = getattr(capture, '_aot_mutation_records', None) or []
        if record is not None and record.mutated_input_indices is not None:
            records = [(len(primal_names), record.mutated_input_indices)]
        n_mut = _compute_num_mutations(fg_gm, bg_gm)
        exact = _exact_aot_mutation_count(primal_names, records)
        if exact is not None:
            # Authoritative: the structural formula overcounts when forward
            # has non-differentiable extra user outputs.
            n_mut = exact

        meta: dict = {
            "exported_by": "export_aten_program",
            "primal_names": primal_names,
        }

        from torch.utils._pytree import tree_flatten
        user_leaves, _ = tree_flatten(capture.forward_user_output)
        tensor_outputs = sum(isinstance(value, torch.Tensor) for value in user_leaves)
        if tensor_outputs:
            meta["num_real_outputs"] = tensor_outputs

        uio_raw = getattr(capture, '_user_input_ordering', None)
        if uio_raw:
            # Lifted-constant slots become "const"; their values go to the _consts.pt sidecar install binds.
            _lifted = getattr(capture, '_lifted_const_values', None) or {}
            uio_out: list = []
            for _uid, p in enumerate(uio_raw):
                if isinstance(p, int):
                    uio_out.append(p)
                elif _uid in _lifted:
                    uio_out.append("const")
                else:
                    uio_out.append(None)
            meta["user_input_order"] = uio_out
            if _lifted:
                # install's own path helper, so install finds the sidecar.
                from torch_graph._aot_mutation import _lifted_consts_path
                torch.save({str(k): v.cpu() for k, v in _lifted.items()},
                           _lifted_consts_path(out))

        if n_mut == 0:
            meta["num_mutations"] = 0
            meta["mutated_buffers"] = []
        else:
            buffer_set = set(capture.buffer_names or [])
            exact_buffers = _exact_mutated_buffer_paths(
                primal_names, records, buffer_set
            )
            if exact is not None and exact_buffers is not None:
                meta["num_mutations"] = n_mut
                meta["mutated_buffers"] = exact_buffers
            else:
                # Cannot prove the layout (no aot flags — e.g. the
                # torch.export fallback).  Omit the keys: guessing "first N
                # buffer primals" corrupts a read-only buffer that precedes
                # a mutated one.
                meta["mutation_layout_unavailable"] = (
                    "aot_autograd per-input mutation flags were not "
                    "captured; pass num_mutations=/mutated_buffers= to "
                    "install_from_file explicitly"
                )
                logger.warning(
                    "export_aten_program(%s): %d functionalized mutation "
                    "output(s) detected but their exact identity is "
                    "unavailable; the .meta sidecar omits the mutation "
                    "layout and install_from_file will require explicit "
                    "num_mutations=/mutated_buffers=.",
                    out, n_mut,
                )

        meta["file_hash"] = hashlib.sha256(out.read_bytes()).hexdigest()[:12]

        with open(out.with_suffix('.meta'), 'w') as f:
            json.dump(meta, f, indent=2)
    except Exception as e:
        logger.warning(
            "export_aten_program(%s): failed to write .meta sidecar: %s",
            out, e,
        )


def _find_frag_input_link(capture, frag_idx, t):
    """Find the unique byte-identical earlier output (then input) feeding this fragment input.
    Ambiguous matches return None: linking a lookalike would hide a corrupted true producer."""
    matches = []
    for f in range(frag_idx - 1, -1, -1):
        out = (capture.per_frag_fw_output[f]
               if f < len(capture.per_frag_fw_output) else None)
        outs = out if isinstance(out, tuple) else ((out,) if out is not None else ())
        for k, o in enumerate(outs):
            if _bitwise_equal(o, t):
                matches.append({"kind": "output", "frag": f, "index": k})
    if len(matches) == 1:
        return matches[0]
    if matches:
        return None  # ambiguous among recomputed outputs
    for f in range(frag_idx - 1, -1, -1):
        inp = (capture.per_frag_fw_inputs[f]
               if f < len(capture.per_frag_fw_inputs) else None)
        for k, o in enumerate(inp or []):
            if _bitwise_equal(o, t):
                matches.append({"kind": "input", "frag": f, "index": k})
    return matches[0] if len(matches) == 1 else None
