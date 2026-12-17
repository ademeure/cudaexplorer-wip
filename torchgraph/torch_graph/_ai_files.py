"""The auto_install cache on disk: .meta sidecars, user-edit detection, quarantine and side artifacts."""

from __future__ import annotations

import hashlib
import json
import logging
import types
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from torch_graph._aot_mutation import _lifted_consts_path

logger = logging.getLogger("torch_graph")


def _find_forward_in_module(aten_mod) -> Callable | None:
    if hasattr(aten_mod, 'forward'):
        return aten_mod.forward
    for attr_name in dir(aten_mod):
        if attr_name.startswith('_'):
            continue
        attr = getattr(aten_mod, attr_name)
        if callable(attr):
            return attr
    return None


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _read_meta_status(path: Path) -> tuple[dict, bool, str | None]:
    meta_path = path.with_suffix('.meta')
    if not meta_path.exists():
        return {}, False, "missing"
    try:
        with open(meta_path) as f:
            return json.load(f), True, None
    except Exception as e:
        logger.debug("Failed to read meta %s: %s", meta_path, e)
        return {}, False, f"corrupt: {e}"


def _has_user_modified_from_meta(path: Path, meta: dict) -> bool:
    original_hash = meta.get("file_hash")
    if original_hash is None:
        return False
    return _file_hash(path) != original_hash


def _has_user_modified(path: Path) -> bool:
    meta, ok, _ = _read_meta_status(path)
    if not ok:
        return True
    return _has_user_modified_from_meta(path, meta)


def _existing_user_modified(path: Path) -> bool:
    if not path.exists():
        return False
    meta, ok, _ = _read_meta_status(path)
    return ok and _has_user_modified_from_meta(path, meta)


def _read_meta(path: Path) -> dict:
    meta, ok, _ = _read_meta_status(path)
    return meta if ok else {}


def _json_compatible(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_json_compatible(v) for v in value]
    if isinstance(value, list):
        return [_json_compatible(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_compatible(v) for k, v in value.items()}
    return value


def _load_lifted_consts(consts_path: Path, model) -> dict:
    """Load the lifted-constant sidecar (str keys back to int slot uids); the caller owns the
    missing-sidecar policy."""
    try:
        dev = next(model.parameters()).device
    except StopIteration:
        dev = "cpu"
    raw = torch.load(consts_path, weights_only=True, map_location=dev)
    return {int(k): v for k, v in raw.items()}


def _write_meta(path: Path, info: dict) -> None:
    if path.exists():
        info["file_hash"] = _file_hash(path)
    meta_path = path.with_suffix('.meta')
    with open(meta_path, 'w') as f:
        json.dump(info, f, indent=2)


def _orphan_cache_file(cache_path: Path) -> Path:
    """Move a non-loadable cache .py (and an unreadable .meta) aside instead of overwriting it;
    refuse recapture if a rename fails."""
    def _orphan_target(p: Path) -> Path:
        cand = p.with_name(p.name + ".orphaned")
        i = 1
        while cand.exists():
            cand = p.with_name(f"{p.name}.orphaned.{i}")
            i += 1
        return cand

    # Preserve the sidecar first: on any failure the source still occupies
    # cache_path, so a later call must re-enter quarantine before recapturing.
    meta_path = cache_path.with_suffix('.meta')
    for path in (meta_path, cache_path):
        if path == meta_path and not path.exists():
            continue
        target = _orphan_target(path)
        try:
            path.rename(target)
        except OSError as e:
            raise RuntimeError(
                f"Cannot preserve cache artifact {path}; refusing to recapture"
            ) from e
        if path == cache_path:
            orphan = target
    return orphan


def _cleanup_partial_cache(cache_path: Path) -> None:
    for ext in (".py", ".pt", ".meta", ".json"):
        p = cache_path.with_suffix(ext)
        try:
            if p.exists():
                p.unlink()
        except OSError as e:
            logger.debug("Failed to clean up %s: %s", p, e)
    consts = _lifted_consts_path(cache_path)
    try:
        if consts.exists():
            consts.unlink()
    except OSError as e:
        logger.debug("Failed to clean up %s: %s", consts, e)


def _generate_graph(capture, cache_path: Path, variant: str) -> None:
    try:
        from torch_graph.visualizer import GraphVisualizer

        fw_gm = capture.forward_graphs[0].graph_module
        bw_gm = (capture.backward_graphs[0].graph_module
                 if capture.backward_graphs else None)

        stem = cache_path.stem  # e.g. GPT_abc_2a_train_aten
        html_path = cache_path.parent / f"{stem}.html"
        viz = GraphVisualizer(fw_gm)
        viz.save_html(
            str(html_path),
            title=f"aten — {variant}",
            source_map=capture.source_map,
            backward_source=bw_gm,
        )
        logger.info(f"Saved graph: {html_path}")
    except Exception as e:
        logger.warning(f"Graph generation failed for variant '{variant}': {e}")


def _dump_h5(capture, cache_path: Path, variant: str) -> None:
    try:
        from torch_graph.op_dump import dump_grouped_tensors

        h5_path = cache_path.parent / f"{cache_path.stem}.h5"
        dump_grouped_tensors(
            capture,
            str(h5_path),
            group_by=["line", "module"],
            which="both",
            include_params=True,
            stats=True,
        )
        logger.info(f"Saved H5 dump: {h5_path}")
    except Exception as e:
        logger.warning(f"H5 dump failed for variant '{variant}': {e}")


def _validate_model_shapes(
    model: nn.Module,
    aten_mod: types.ModuleType,
    param_paths: list[str],
    label: str = "",
) -> None:
    from torch_graph.install import _validate_shapes
    _validate_shapes(model, param_paths, aten_mod.forward, label=label or type(model).__name__)


def _serialize_input_shapes(args: tuple, kwargs: dict) -> list[dict]:
    shapes = []
    for a in args:
        if isinstance(a, torch.Tensor):
            shapes.append({"shape": list(a.shape), "dtype": str(a.dtype)})
        else:
            shapes.append({"type": type(a).__name__})
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            shapes.append({"name": k, "shape": list(v.shape), "dtype": str(v.dtype)})
    return shapes


def _install_model_from_module(
    model: nn.Module,
    aten_mod: types.ModuleType,
    param_paths: list[str],
    *,
    num_real_outputs: int = 1,
    num_mutations: int = 0,
    mutated_buffers: list[str] | None = None,
    user_input_order: list[int | None] | None = None,
    lifted_consts: dict[int, torch.Tensor] | None = None,
) -> None:
    from torch_graph.install import install
    install(
        model, aten_mod,
        validate=False,  # already validated
        param_paths=param_paths,
        num_real_outputs=num_real_outputs,
        num_mutations=num_mutations,
        mutated_buffers=mutated_buffers or [],
        user_input_order=user_input_order,
        lifted_consts=lifted_consts,
    )
