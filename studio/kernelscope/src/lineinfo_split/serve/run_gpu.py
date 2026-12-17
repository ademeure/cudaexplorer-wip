"""Recover execution identity from an older capture without changing its stored row."""
from __future__ import annotations

import os
from collections import OrderedDict
from threading import Lock

from rsi_core import serve_mode
from .. import items
from ..items import views
from ..statkey import stat_key

from . import exptree


# Only board names survive a read, never a decoded capture or its user payload.
_BOARDS = OrderedDict()
_BOARD_LIMIT = 4096
_BOARD_LOCK = Lock()
_BOARD_EPOCH = 0


def _forget_scope(data_dir=None):
    global _BOARD_EPOCH
    prefix = os.path.realpath(data_dir) + os.sep if data_dir is not None else None
    with _BOARD_LOCK:
        _BOARD_EPOCH += 1
        for path in tuple(_BOARDS):
            if prefix is None or path.startswith(prefix):
                _BOARDS.pop(path, None)


items.on_forget_scope(_forget_scope)


def _capture_device(path):
    keep = not serve_mode.keep_nothing()
    key = stat_key(path)
    with _BOARD_LOCK:
        epoch = _BOARD_EPOCH
        hit = _BOARDS.pop(path, None) if keep else None
        if keep and key is not None and hit is not None and hit[0] == key:
            _BOARDS[path] = hit
            return hit[1]
    doc, st = views.read_json_stat(path, exptree.MAX_JSON_BYTES)
    prov = doc.get("run_provenance") if isinstance(doc, dict) else None
    gpu = prov.get("gpu") if isinstance(prov, dict) else None
    device = gpu.get("device_name") if isinstance(gpu, dict) else None
    device = device if isinstance(device, str) and device.strip() else None
    # I/O never holds up erasure. A forgotten in-flight read cannot refill the cache.
    from ..statkey import from_stat
    if keep and isinstance(doc, dict) and st is not None and key == from_stat(st):
        with _BOARD_LOCK:
            if epoch == _BOARD_EPOCH:
                _BOARDS[path] = (key, device)
                while len(_BOARDS) > _BOARD_LIMIT:
                    _BOARDS.popitem(last=False)
    return device


def with_capture_gpu(cfg, row: dict) -> dict:
    """The row with its saved board when row-level identity is missing.

    Resolve only files inside the data directory, through the bounded JSON reader.
    Only the board name is cached by capture path and file identity. Ephemeral
    requests retain nothing here, including under low retention.
    Never put the enriched row in an index cache, whose identity covers only the index.
    """
    gpu = row.get("gpu") if isinstance(row.get("gpu"), dict) else {}
    if gpu.get("device_name"):
        return row
    rel = row.get("ktime_file") or row.get("sasstrace_file")
    if not isinstance(rel, str) or not rel:
        return row
    from ..launch.roots import item_file
    base = os.path.realpath(cfg.data_dir)
    try:
        resolved, refusal = item_file(cfg, "capture", rel)
        if refusal is not None:
            return row
        path = os.path.realpath(os.path.join(base, resolved))
        if os.path.commonpath((base, path)) != base:
            return row
    except (OSError, ValueError):
        return row
    device = _capture_device(path)
    return dict(row, gpu={**gpu, "device_name": device}) if device else row


def export_identity(cfg):
    """A request's lazy lookup for older H5 exports that lack their board attribute."""
    rows = None

    def enrich(attrs):
        nonlocal rows
        if not isinstance(attrs, dict) or attrs.get("device_name") or not attrs.get("run_id"):
            return attrs
        if rows is None:
            rows = {}
        if attrs["run_id"] not in rows:
            from lineinfo_split.items import run_items
            rows[attrs["run_id"]] = run_items.row(cfg.data_dir, attrs["run_id"])
        row = rows.get(attrs["run_id"])
        if row is None or any(attrs.get(k) and attrs[k] != row.get(k)
                              for k in ("artifact", "function", "gpu_type")):
            return attrs
        gpu = with_capture_gpu(cfg, row).get("gpu") or {}
        device = gpu.get("device_name") if isinstance(gpu, dict) else None
        return dict(attrs, device_name=device) if device else attrs

    return enrich
