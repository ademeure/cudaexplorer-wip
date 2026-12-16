"""Data spec resolution: spec string -> torch.Tensor."""

import math
import os

import numpy as np


# Defense in depth: callers are trusted today, but an agent-controlled ``n=10**12`` would OOM
# before any validator, inf/nan parse as constants, and the file fallback reads any path.
_MAX_SPEC_ELEMS = 1 << 30  # about 1 GiB for fp32


def _check_finite(val: float, field: str, spec: str):
    if not math.isfinite(val):
        raise ValueError(
            f"{field} spec value must be finite (no inf/nan); "
            f"got {val!r} from spec {spec!r}")


def from_spec(spec, dtype=None, n=1024, device='cpu', seed=None):
    """Resolve a spec string (zeros, ones, const:V, seq, seq:K, rand, rand:A:B, randn,
    randn:M:S or a file path) to ``n`` elements of ``dtype`` (float32) on ``device``;
    ``seed`` None is nondeterministic."""
    import torch

    if dtype is None:
        dtype = torch.float32

    if not isinstance(n, int) or n < 0:
        raise ValueError(
            f"from_spec: n must be a non-negative int, got {n!r}")
    if n > _MAX_SPEC_ELEMS:
        raise ValueError(
            f"from_spec: n={n} exceeds cap {_MAX_SPEC_ELEMS} "
            "(≈1 GiB fp32). Use a smaller spec or load from a "
            "pre-existing file.")

    if seed is not None:
        torch.manual_seed(seed)

    if spec == 'zeros':
        return torch.zeros(n, dtype=dtype, device=device)
    elif spec == 'ones':
        return torch.ones(n, dtype=dtype, device=device)
    elif spec.startswith('const:'):
        try:
            val = float(spec[6:])
        except ValueError as exc:
            raise ValueError(
                f"const: spec requires a numeric value; got {spec!r}. "
                f"Example: 'const:3.14' or 'const:-1'.") from exc
        _check_finite(val, "const:", spec)
        return torch.full((n,), val, dtype=dtype, device=device)
    elif spec == 'seq':
        return torch.arange(n, dtype=dtype, device=device)
    elif spec.startswith('seq:'):
        try:
            start = float(spec[4:])
        except ValueError as exc:
            raise ValueError(
                f"seq: spec requires a numeric start; got {spec!r}. "
                f"Example: 'seq:5' → [5, 6, 7, ...].") from exc
        _check_finite(start, "seq:", spec)
        return torch.arange(start, start + n, dtype=dtype, device=device)
    elif spec == 'rand':
        return torch.rand(n, dtype=dtype, device=device)
    elif spec.startswith('rand:'):
        parts = spec[5:].split(':')
        if len(parts) != 2:
            raise ValueError(
                f"rand: spec requires 'rand:LO:HI' (2 floats); got {spec!r}. "
                f"Example: 'rand:0:1' for uniform [0, 1).")
        try:
            lo, hi = float(parts[0]), float(parts[1])
        except ValueError as exc:
            raise ValueError(
                f"rand: spec's LO and HI must be numeric; got {spec!r}. "
                f"Example: 'rand:-1:1'.") from exc
        _check_finite(lo, "rand:LO", spec)
        _check_finite(hi, "rand:HI", spec)
        return lo + (hi - lo) * torch.rand(n, dtype=dtype, device=device)
    elif spec == 'randn':
        return torch.randn(n, dtype=dtype, device=device)
    elif spec.startswith('randn:'):
        parts = spec[6:].split(':')
        if len(parts) != 2:
            raise ValueError(
                f"randn: spec requires 'randn:MEAN:STD' (2 floats); got "
                f"{spec!r}. Example: 'randn:0:1' for standard normal.")
        try:
            mean, std = float(parts[0]), float(parts[1])
        except ValueError as exc:
            raise ValueError(
                f"randn: spec's MEAN and STD must be numeric; got {spec!r}. "
                f"Example: 'randn:0:0.5'.") from exc
        _check_finite(mean, "randn:MEAN", spec)
        _check_finite(std, "randn:STD", spec)
        return mean + std * torch.randn(n, dtype=dtype, device=device)
    else:
        return _load_file_spec(spec, dtype, n, device)


_TORCH_TO_NP = None

def _torch_to_np(dtype):
    import torch
    global _TORCH_TO_NP
    if _TORCH_TO_NP is None:
        _TORCH_TO_NP = {
            torch.float32: np.float32, torch.int32: np.int32,
            torch.float16: np.float16, torch.float64: np.float64,
            torch.uint8: np.uint8,
        }
    return _TORCH_TO_NP.get(dtype, np.float32)


def _load_file_spec(spec, dtype, n, device):
    import torch

    path = spec
    if path.startswith('file:'):
        path = path[5:]

    name = None
    if ':' in path:
        path, name = path.rsplit(':', 1)

    ext = os.path.splitext(path)[1].lower()

    if ext in ('.pt', '.pth'):
        data = torch.load(path, map_location='cpu', weights_only=True)
        if isinstance(data, dict):
            tensor = data[name] if name else next(iter(data.values()))
        elif isinstance(data, (list, tuple)):
            tensor = data[0] if not name else data[int(name)]
        else:
            tensor = data
        tensor = tensor.to(dtype).flatten()[:n]
        if len(tensor) < n:
            tensor = torch.cat([tensor, torch.zeros(n - len(tensor), dtype=dtype)])
        return tensor.to(device)

    elif ext in ('.h5', '.hdf5'):
        import h5py
        if not name:
            raise ValueError("HDF5 files require dataset name: path.h5:dataset")
        with h5py.File(path, 'r') as f:
            arr = f[name][:]
        np_dtype = _torch_to_np(dtype)
        arr = arr.astype(np_dtype).flatten()[:n]
        if len(arr) < n:
            arr = np.concatenate([arr, np.zeros(n - len(arr), dtype=np_dtype)])
        return torch.from_numpy(arr).to(device)

    else:
        np_dtype = _torch_to_np(dtype)
        arr = np.fromfile(path, dtype=np_dtype, count=n)
        if len(arr) < n:
            arr = np.concatenate([arr, np.zeros(n - len(arr), dtype=np_dtype)])
        return torch.from_numpy(arr[:n].copy()).to(device)
