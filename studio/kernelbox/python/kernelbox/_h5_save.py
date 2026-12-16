"""Writers behind ``TensorDict.save`` for ``.h5`` and ``.pt``; h5.py re-exports every name."""
from __future__ import annotations

import torch


def _cpu_detach(value):
    """A tensor detached on the CPU (load() drops requires_grad anyway); other values pass."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return value


def _save_h5(path, data):
    """Write a dict to HDF5: tensors become top-level datasets, other values file
    attrs (JSON-encoded where needed). bf16 widens to float32 tagged ``torch_dtype``,
    which the loader narrows back."""
    import json
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "TensorDict.save(path='*.h5') requires h5py. "
            "Install with `pip install h5py` or use .pt format.") from exc

    # Atomic: a reader sees the old file or the new one. The temp is 0600, as the tempfile this
    # replaced made it, and is not flushed, as it never was.
    from rsi_core.io import atomic_path
    with atomic_path(path, create_mode=0o600, fsync=False) as tmp_path:
        with h5py.File(tmp_path, "w") as f:
            for key, value in data.items():
                if key == "__attrs__" and isinstance(value, dict):
                    for ak, av in value.items():
                        f.attrs[ak] = _encode_h5_attr(av, json)
                    continue
                value = _cpu_detach(value)
                if isinstance(value, torch.Tensor):
                    torch_dtype_str = str(value.dtype)
                    # numpy has no bf16: widen to float32 (no loss beyond bf16's own) and flag it.
                    if value.dtype == torch.bfloat16:
                        np_view = value.to(torch.float32).numpy()
                    else:
                        np_view = value.numpy()
                    ds = f.create_dataset(key, data=np_view)
                    # load() restores bf16 from this.
                    ds.attrs["torch_dtype"] = torch_dtype_str
                else:
                    f.attrs[key] = _encode_h5_attr(value, json)


def _encode_h5_attr(value, json_mod):
    """Scalars pass through; everything else is JSON-encoded (HDF5 attrs are scalar-only)."""
    if isinstance(value, (int, float, bool, str, bytes)):
        return value
    try:
        return json_mod.dumps(value)
    except (TypeError, ValueError):
        return str(value)


def _save_pt(path, data):
    """Write a dict with torch.save, tensors detached on the CPU first; atomic (rsi_core.io), with
    pickle_protocol=2 for deterministic bytes."""
    from rsi_core.io import atomic_path
    to_save = {k: _cpu_detach(v) for k, v in data.items()}
    with atomic_path(path, create_mode=0o600, fsync=False) as tmp_path:   # see _save_h5
        torch.save(to_save, tmp_path, pickle_protocol=2)
