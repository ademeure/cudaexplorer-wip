"""Tensor I/O: load .h5 and .pt files into TensorDicts, the format chosen by extension.

``d = kbox.h5.load("model.h5"); y = d.x @ d.weights + d.bias``; ``input, expected =
kbox.h5.load_test("mlp.pt")``; ``kbox.h5.dump_diff("debug.h5", expected=[exp], actual=[out])``."""

import os
import operator
import torch

from rsi_core import identity as _identity

_NP_TO_TORCH = None

# Bound cached entries and single dataset reads; env overrides are clamped so they can neither
# disable loading nor remove the memory guard.
from kerneltools import knobs


def _env_int(name: str, default: int,
             min_val: int, max_val: int) -> int:
    return knobs.env_int(name, default, low=min_val, low_mode="clamp",
                        high=max_val, high_mode="clamp")


_MAX_H5_DATASET_BYTES = _env_int(
    "KBOX_H5_MAX_DATASET_BYTES",
    default=512 * 1024 * 1024,   # 512 MB per dataset
    min_val=1024,
    max_val=16 * 1024 * 1024 * 1024)  # ≤ 16 GB, bounds RSS
_MAX_H5_CACHE_ENTRIES = _env_int(
    "KBOX_H5_MAX_CACHE_ENTRIES",
    default=128,
    min_val=1,
    max_val=100000)


def _check_dataset_size(name: str, ds) -> None:
    try:
        nbytes = int(ds.nbytes)
    except Exception:
        return  # non-dataset or unknown size; let downstream handle
    if nbytes > _MAX_H5_DATASET_BYTES:
        raise ValueError(
            f"h5 dataset {name!r} is {nbytes} bytes; exceeds cap "
            f"{_MAX_H5_DATASET_BYTES}. Set "
            f"KBOX_H5_MAX_DATASET_BYTES to raise the limit.")


import collections as _collections
# FIFO: hits deliberately do not reorder entries.
load_cache: _collections.OrderedDict = _collections.OrderedDict()


def _cache_tag(abs_path):
    # The full stat (rsi_core.identity.stat_sig): a same-size rewrite that restores the mtime (cp -p,
    # touch -r, rsync) still moves the ctime, which no tool sets back.
    return _identity.stat_sig(os.stat(abs_path))


def _cache_get(cache_key, cache_tag):
    cached = load_cache.get(cache_key)
    if cached is not None and cached[0] == cache_tag:
        return cached[1]
    return None


def _cache_put(cache_key, cache_tag, result, abs_path):
    """Keep ``result`` only when the file still has the stat it was read under: a write that landed
    during the read gives bytes no later stat describes."""
    try:
        if _cache_tag(abs_path) != cache_tag:
            return
    except OSError:
        return
    load_cache[cache_key] = (cache_tag, result)
    while len(load_cache) > _MAX_H5_CACHE_ENTRIES:
        load_cache.popitem(last=False)

def _storage_copy(storage):
    """A copy of a tensor storage. A CPU one is copied by numpy, one memcpy on this thread, because
    torch's own copy of a storage past its grain size wakes the intra-op thread pool, which on a
    loaded box cost 12 to 27 ms for a 128 KiB table against about 0.1 ms here."""
    if storage.device.type != "cpu":
        return storage.clone()
    src = torch.empty(0, dtype=torch.uint8).set_(storage)
    return torch.from_numpy(src.numpy().copy()).untyped_storage()


def _handout(result):
    """A TensorDict of ``result`` for one caller. Each tensor is on a fresh copy of its storage,
    laid out as loaded (strides, offset, a broadcast layout's small storage, and tensors that share
    a storage still share one copy), two keys that name one tensor still name one tensor, and every
    other value is deep-copied. A caller's write, in place or by a kernel through the data pointer
    (which no version counter sees), then reaches neither the cache nor another caller. Torch has
    no read-only tensor to hand out instead."""
    import copy
    out = TensorDict()
    storages: dict = {}
    made: dict = {}
    for k, v in result.items():
        if not isinstance(v, torch.Tensor):
            out[k] = copy.deepcopy(v)
            continue
        if id(v) not in made:
            if v.layout != torch.strided:
                t = v.clone()
            else:
                storage = v.untyped_storage()
                key = (storage.data_ptr(), storage.nbytes(), str(v.device))
                if key not in storages:
                    storages[key] = _storage_copy(storage)
                t = torch.empty(0, dtype=v.dtype, device=v.device).set_(
                    storages[key], v.storage_offset(), v.size(), v.stride())
                if v.requires_grad:
                    t.requires_grad_()
            made[id(v)] = t
        out[k] = made[id(v)]
    return out


_H5_EXTS = {".h5", ".hdf5"}
_PT_EXTS = {".pt", ".pth"}
_ALL_EXTS = _H5_EXTS | _PT_EXTS


class TensorDict(dict):
    """A dict whose keys are also attributes: ``d.x @ d.w`` is ``d["x"] @ d["w"]``."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

    def __dir__(self):
        return list(self.keys()) + list(super().__dir__())

    def __repr__(self):
        lines = []
        for k, v in self.items():
            if isinstance(v, torch.Tensor):
                lines.append(f"  {k}: {v.dtype} {list(v.shape)}")
            else:
                lines.append(f"  {k}: {v!r}")
        return "TensorDict(\n" + "\n".join(lines) + "\n)"

    def save(self, path):
        """Write to ``.h5``/``.hdf5`` or ``.pt``/``.pth`` by extension, the inverse of
        :func:`load`. Tensors go to CPU first; non-tensor values become HDF5 attrs (or plain .pt
        entries). Dtype, shape and values round-trip; the device does not."""
        ext = os.path.splitext(path)[1].lower()
        if ext in _H5_EXTS:
            _save_h5(path, self)
        elif ext in _PT_EXTS:
            _save_pt(path, self)
        else:
            raise ValueError(
                f"TensorDict.save: unsupported extension {ext!r} "
                f"for path {path!r}. Expected one of "
                f"{sorted(_ALL_EXTS)}.")


def _get_np_dtype_map():
    global _NP_TO_TORCH
    if _NP_TO_TORCH is not None:
        return _NP_TO_TORCH
    import numpy as np
    _NP_TO_TORCH = {
        np.dtype("float16"): torch.float16,
        np.dtype("float32"): torch.float32,
        np.dtype("float64"): torch.float64,
        np.dtype("int8"):    torch.int8,
        np.dtype("int16"):   torch.int16,
        np.dtype("int32"):   torch.int32,
        np.dtype("int64"):   torch.int64,
        np.dtype("uint8"):   torch.uint8,
        np.dtype("bool"):    torch.bool,
    }
    return _NP_TO_TORCH


_TORCH_DTYPE_NAMES = {
    "torch.bfloat16": torch.bfloat16,
    "torch.float16":  torch.float16,
    "torch.float32":  torch.float32,
    "torch.float64":  torch.float64,
}


def _to_tensor(np_arr, dtype_map, device, torch_dtype_attr=None):
    import numpy as np
    import warnings

    # A scalar dataset loads as a numpy scalar: make it an ndarray for torch.from_numpy.
    np_arr = np.asarray(np_arr)
    pt_dtype = dtype_map.get(np_arr.dtype)
    if pt_dtype is not None:
        t = torch.from_numpy(np_arr).to(dtype=pt_dtype, device=device)
    else:
        # Dtypes torch does not map (complex, object, structured) fall back to float32 as always,
        # with a RuntimeWarning so the loss (an imaginary part) is visible.
        warnings.warn(
            f"kernelbox.h5: numpy dtype {np_arr.dtype!r} has no direct "
            "torch mapping; casting via astype('float32'). If this is a "
            "complex array, the imaginary part is discarded.",
            RuntimeWarning,
            stacklevel=2,
        )
        t = torch.from_numpy(np_arr.astype("float32")).to(device=device)
    if torch_dtype_attr and torch_dtype_attr in _TORCH_DTYPE_NAMES:
        t = t.to(_TORCH_DTYPE_NAMES[torch_dtype_attr])
    return t


def _restore_torch_strides(tensor, strides, name):
    """Recreate a logical H5 tensor with an explicitly recorded layout."""
    if strides is None:
        return tensor
    raw_strides = strides
    try:
        strides = tuple(operator.index(value) for value in strides)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"h5 dataset {name!r} has invalid torch_strides={raw_strides!r}"
        ) from exc
    if len(strides) != tensor.ndim or any(value < 0 for value in strides):
        raise ValueError(
            f"h5 dataset {name!r} has invalid torch_strides={strides} "
            f"for shape {tuple(tensor.shape)}")
    storage_elems = 0 if tensor.numel() == 0 else 1 + sum(
        (size - 1) * stride
        for size, stride in zip(tensor.shape, strides)
    )
    storage_bytes = storage_elems * tensor.element_size()
    if storage_bytes > _MAX_H5_DATASET_BYTES:
        raise ValueError(
            f"h5 dataset {name!r} torch_strides require {storage_bytes} "
            f"bytes of backing storage; exceeds cap {_MAX_H5_DATASET_BYTES}")
    if strides == tensor.stride():
        return tensor
    # Prove the non-broadcast dimensions do not alias before copy_: PyTorch's overlap
    # detector gives up on many gapped layouts and copy_ misses some (shape (2, 3), strides
    # (1, 1)). Sorted by stride, each dimension must start past the span of all lower ones;
    # anything unprovable fails loudly.
    occupied_span = 1
    for stride, size in sorted(zip(strides, tensor.shape)):
        if size <= 1 or stride == 0:
            continue
        if stride < occupied_span:
            raise ValueError(
                f"h5 dataset {name!r} has unsupported overlapping "
                f"torch_strides={strides}")
        occupied_span += (size - 1) * stride
    restored = torch.empty_strided(
        tensor.shape, strides, dtype=tensor.dtype, device=tensor.device)
    broadcast_dims = tuple(
        dim for dim, (size, stride) in enumerate(zip(tensor.shape, strides))
        if size > 1 and stride == 0
    )
    try:
        if broadcast_dims:
            # copy_ rejects a broadcast destination: fill one representative per zero-stride alias,
            # after proving the H5 values agree exactly (an integer view equates identical NaNs but
            # keeps signed zeros and NaN payloads apart).
            index = tuple(
                0 if dim in broadcast_dims else slice(None)
                for dim in range(tensor.ndim)
            )
            representative = tensor[index]
            expanded = representative
            for dim in broadcast_dims:
                expanded = expanded.unsqueeze(dim)
            expanded = expanded.expand_as(tensor)
            bit_dtype = {
                1: torch.int8,
                2: torch.int16,
                4: torch.int32,
                8: torch.int64,
            }[tensor.element_size()]
            if not torch.equal(tensor.view(bit_dtype), expanded.view(bit_dtype)):
                raise ValueError(
                    f"h5 dataset {name!r} has inconsistent values for "
                    f"aliased torch_strides={strides}")
            restored[index].copy_(representative)
        else:
            restored.copy_(tensor)
    except RuntimeError as exc:
        raise ValueError(
            f"h5 dataset {name!r} has unsupported overlapping "
            f"torch_strides={strides}") from exc
    return restored


def load(path, device="cuda", keys=None):
    """Load an ``.h5`` (h5py) or ``.pt`` file into a :class:`TensorDict`.

    Groups and nested dicts flatten with ``/``; file attributes and non-tensor values go under
    ``__attrs__``. A dataset's ``torch_strides`` attribute restores a recorded non-overlapping
    or consistent broadcast layout. Results are cached by (path, the file's full stat, device,
    keys), so a hot reload in ``kbox iterate`` reads no file; each call hands out its own copy, so
    what a caller writes into it never shows in a later load. ``keys`` loads only those datasets."""
    abs_path = os.path.abspath(path)
    ext = os.path.splitext(abs_path)[1].lower()
    if ext not in _ALL_EXTS:
        raise ValueError(
            f"Unsupported format '{ext}'. Use: {', '.join(sorted(_ALL_EXTS))}")

    cache_tag = _cache_tag(abs_path)
    # keys=[] means no datasets and must not alias the full-load (None) entry.
    cache_key = (abs_path, device,
                 None if keys is None else tuple(sorted(keys)))

    cached = _cache_get(cache_key, cache_tag)
    if cached is not None:
        return _handout(cached)

    if ext in _H5_EXTS:
        result = _load_h5(abs_path, device, keys)
    else:
        result = _load_pt(abs_path, device, keys)

    _cache_put(cache_key, cache_tag, result, abs_path)
    return _handout(result)


def _load_h5(abs_path, device, keys):
    import h5py

    result = TensorDict()
    attrs = {}
    dtype_map = _get_np_dtype_map()

    with h5py.File(abs_path, "r") as f:
        _load_h5_group(f, result, attrs, dtype_map, device, keys, "")

    if attrs:
        result["__attrs__"] = attrs
    return result


def _load_h5_group(group, result, attrs, dtype_map, device, keys, prefix):
    import h5py

    for k in group:
        lnk = group.get(k, getlink=True)
        if isinstance(lnk, h5py.ExternalLink):
            raise ValueError(
                f"HDF5 external link {k!r} refused — h5.load reads only "
                "self-contained files")
        v = group[k]
        full_key = k if not prefix else f"{prefix}/{k}"
        if isinstance(v, h5py.Group):
            if isinstance(lnk, h5py.SoftLink):
                continue  # soft-linked groups can cycle; their members
            _load_h5_group(v, result, attrs, dtype_map, device, keys,
                           full_key)  # resolve via their hard path anyway
        else:
            if keys is not None and full_key not in keys:
                continue
            if getattr(v, "is_virtual", False) or getattr(v, "external", None):
                raise ValueError(
                    f"HDF5 virtual/external-storage dataset {full_key!r} "
                    "refused — it can map bytes from other files")
            td = v.attrs.get("torch_dtype", None)
            _check_dataset_size(full_key, v)
            if "stored_as" in v.attrs:
                # An op-dump storage encoding (fp8 raw bytes in a torch_graph
                # case file): one decode reads it.
                from tg_opdump import to_torch
                tensor = to_torch(v[()], dict(v.attrs), device)
            else:
                tensor = _to_tensor(v[()], dtype_map, device, td)
            result[full_key] = _restore_torch_strides(
                tensor, v.attrs.get("torch_strides"), full_key)

    for k, v in group.attrs.items():
        attrs[f"{prefix}/{k}" if prefix else k] = v


def _load_pt(abs_path, device, keys):
    # torch.load materializes everything, so reject oversized files first; the serialized size
    # closely bounds load-time RSS.
    try:
        _file_size = os.path.getsize(abs_path)
    except OSError as _e:
        raise ValueError(
            f".pt file stat failed: {type(_e).__name__}: {_e}"
        ) from _e
    if _file_size > _MAX_H5_DATASET_BYTES:
        raise ValueError(
            f".pt file is {_file_size} bytes; exceeds cap "
            f"{_MAX_H5_DATASET_BYTES}. Set "
            f"KBOX_H5_MAX_DATASET_BYTES to raise the limit.")

    # Never fall back to unrestricted pickle loading for user files.
    raw = torch.load(abs_path, map_location=device, weights_only=True)

    result = TensorDict()
    attrs = {}

    if isinstance(raw, dict):
        _flatten_dict(raw, result, attrs, device, keys, "")
    elif isinstance(raw, (list, tuple)):
        for i, v in enumerate(raw):
            k = str(i)
            if keys is not None and k not in keys:
                continue
            if isinstance(v, torch.Tensor):
                result[k] = v if v.device == torch.device(device) else v.to(device)
            else:
                attrs[k] = v
    elif isinstance(raw, torch.Tensor):
        result["data"] = raw if raw.device == torch.device(device) else raw.to(device)
    else:
        raise ValueError(
            f".pt file must contain a dict, list, or tensor — "
            f"got {type(raw).__name__}")

    if attrs:
        result["__attrs__"] = attrs
    return result


def _flatten_dict(d, result, attrs, device, keys, prefix):
    for k, v in d.items():
        full_key = k if not prefix else f"{prefix}/{k}"
        # A top-level ``__attrs__`` dict round-trips with save() into attrs, without a prefix.
        if not prefix and k == "__attrs__" and isinstance(v, dict):
            for ak, av in v.items():
                attrs[ak] = av
            continue
        if isinstance(v, dict):
            _flatten_dict(v, result, attrs, device, keys, full_key)
        elif isinstance(v, torch.Tensor):
            if keys is not None and full_key not in keys:
                continue
            result[full_key] = v if v.device == torch.device(device) else v.to(device)
        else:
            attrs[full_key] = v


import re as _re
_SHORT_P = _re.compile(r"^p(\d+)$")
_SHORT_D = _re.compile(r"^d(\d+)$")


def load_graph(path, device="cuda"):
    """Load a torch-graph H5 file: every ``tensors/`` dataset through tg_opdump's
    bit-exact decode, under its short name (``p6``, ``d3``) and its FX name
    (``primals_6``, ``tangents_3``)."""
    import h5py

    abs_path = os.path.abspath(path)
    cache_tag = _cache_tag(abs_path)
    cache_key = (abs_path, device, "__graph__")

    cached = _cache_get(cache_key, cache_tag)
    if cached is not None:
        return _handout(cached)

    from tg_opdump import to_torch   # the one op-dump decode (numpy-only)

    result = TensorDict()

    with h5py.File(abs_path, "r") as f:
        tensors_grp = f.get("tensors", f)
        for name, ds in tensors_grp.items():
            if not hasattr(ds, "shape"):
                continue
            _check_dataset_size(name, ds)
            val = to_torch(ds[()], dict(ds.attrs), device)
            result[name] = val
            m = _SHORT_P.match(name)
            if m:
                result[f"primals_{m.group(1)}"] = val
                continue
            m = _SHORT_D.match(name)
            if m:
                result[f"tangents_{m.group(1)}"] = val

    _cache_put(cache_key, cache_tag, result, abs_path)
    return _handout(result)


def _parse_expected_index(key, prefix):
    """``expected`` and ``expected_0`` -> 0, ``expected_2_blend`` -> 2,
    ``expected_blend`` -> None."""
    if key == prefix:
        return 0
    suffix = key[len(prefix) + 1:]
    head = suffix.split("_", 1)[0]
    try:
        return int(head)
    except ValueError:
        return None


def load_test(path, device="cuda", expected_prefix="expected"):
    """Load a data file split into ``(input TensorDict, [expected tensors])``.

    ``expected`` is one output; ``expected_<i>[_label]`` are several, ordered by ``i``.
    ``got[_<i>]`` (recorded candidate outputs) are skipped, so a re-run stays launch-identical.
    Everything else, attributes included, is input. Raises ValueError with no expected dataset,
    an unnumbered suffix among several, or a duplicate index."""
    d = load(path, device=device)

    inputs = TensorDict()
    expected_raw = {}

    for k, v in d.items():
        if k == "__attrs__":
            continue
        if k == expected_prefix or k.startswith(expected_prefix + "_"):
            expected_raw[k] = v
        elif (k == "got" or k.startswith("got_")) and expected_prefix != "got":
            continue  # recorded candidate outputs: not inputs, not expected
        else:
            inputs[k] = v

    if not expected_raw:
        raise ValueError(
            f"No datasets matching '{expected_prefix}' or "
            f"'{expected_prefix}_*' found in {path}")

    if len(expected_raw) == 1:
        expected = list(expected_raw.values())
    else:
        indexed = {}
        bad_keys = []
        for k, v in expected_raw.items():
            idx = _parse_expected_index(k, expected_prefix)
            if idx is None:
                bad_keys.append(k)
                continue
            if idx in indexed:
                raise ValueError(
                    f"Duplicate expected output index {idx}: "
                    f"'{indexed[idx][0]}' and '{k}'")
            indexed[idx] = (k, v)

        if bad_keys:
            raise ValueError(
                f"Multiple expected outputs but these keys have no "
                f"numeric index: {bad_keys}\n"
                f"  Use: {expected_prefix}_0, {expected_prefix}_1, ... "
                f"or {expected_prefix}_0_name, {expected_prefix}_1_name, ...")

        expected = [indexed[i][1] for i in sorted(indexed)]

    if "__attrs__" in d:
        for ak, av in d["__attrs__"].items():
            inputs[ak] = av

    return inputs, expected


def load_inputs(path, input_keys, expected_keys, device="cuda"):
    """``(inputs, expected)`` as plain lists of tensors, by explicit key names."""
    data = load(path, device=device)
    inputs = [data[k] for k in input_keys]
    expected = [data[k] for k in expected_keys]
    return inputs, expected


# Re-exported: callers and tests reach h5.dump_diff, h5._build_diff, h5._tensor_stats.
from ._h5_diff import (  # noqa: F401  (re-export)
    _build_diff,
    _tensor_stats,
    dump_diff,
)


# Re-exported for TensorDict.save and tests (h5._save_h5, h5._encode_h5_attr, ...).
from ._h5_save import (  # noqa: F401  (re-export)
    _cpu_detach,
    _encode_h5_attr,
    _save_h5,
    _save_pt,
)


# Re-exported: kbox.h5.TestSuite, kbox.h5.load_tests.
from ._test_suite import TestSuite, load_tests  # noqa: F401
