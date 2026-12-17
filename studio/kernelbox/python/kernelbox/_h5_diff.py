"""Diff dumps for the h5 layer: per-output expected, actual, absdiff, reldiff and stats as HDF5
or a .pt pickle by extension (iterate's ``dump=path``). h5.py re-exports every name."""
from __future__ import annotations

import os

import torch

from ._numscope_hook import _align_pair
from ._verify import _abs_diff_and_close, _broadcasts_onto, _rounded_match


_PT_EXTS = (".pt", ".pth")


def _build_diff(expected, actual, names, minimal=False, atol=1e-5, rtol=1e-5):
    """Per-output diff groups ``(name, tensors, meta)``, paired by position. A count mismatch or a
    repeated name raises. Data keeps its own dtype and differences are taken without rounding
    either side first (``_verify._abs_diff_and_close``). An output whose element count differs
    from its expected keeps both sides but no diff, with the reason in meta["error"]."""
    if len(expected) != len(actual):
        raise ValueError(f"{len(actual)} actual outputs for {len(expected)} expected; "
                         "outputs pair by position, so the counts must match")
    if names is None:
        names = [f"output_{i}" for i in range(len(expected))]
    # An HDF5 name with "/" is a path of groups, and readers look for outputs at the top.
    names = [str(name).replace("/", "_") for name in names]
    if len(names) != len(expected):
        raise ValueError(f"{len(names)} names for {len(expected)} outputs")
    if len(set(names)) != len(names):
        raise ValueError(f"output names repeat: {names}")

    groups = []
    for name, exp, act in zip(names, expected, actual):
        if act is None:
            raise ValueError(f"output {name!r} has no actual value")
        exp_cpu = exp.detach().cpu()
        act_cpu = act.detach().cpu()
        meta = {"shape": list(exp.shape), "dtype": str(exp.dtype),
                "actual_dtype": str(act.dtype)}
        if act_cpu.shape != exp_cpu.shape and act_cpu.numel() == exp_cpu.numel():
            # KernelSession outputs are flat: one takes the reference's shape, and other layouts
            # compare in flat order, as _verify does.
            act_cpu, exp_cpu = _align_pair(act_cpu, exp_cpu)
            if act_cpu.shape != exp_cpu.shape:
                meta["note"] = (f"actual shape {list(act.shape)} compared in flat order with "
                                f"expected shape {list(exp.shape)}")
                act_cpu = act_cpu.reshape(exp_cpu.shape)
        elif act_cpu.shape != exp_cpu.shape and _broadcasts_onto(exp_cpu, act_cpu):
            # An expected that broadcasts (a scalar, a row) is compared with every element.
            meta["note"] = f"expected broadcast from shape {list(exp.shape)}"
            exp_cpu = exp_cpu.expand(act_cpu.shape).contiguous()
        tensors = {"expected": exp_cpu, "actual": act_cpu}
        if act_cpu.shape != exp_cpu.shape or act_cpu.is_complex() or exp_cpu.is_complex():
            meta["error"] = ("complex values are not compared" if act_cpu.shape == exp_cpu.shape
                             else f"shape mismatch: actual {list(act.shape)} vs expected "
                                  f"{list(exp.shape)}; no difference is computed")
            groups.append((name, tensors, meta))
            continue
        absdiff, close = _abs_diff_and_close(act_cpu, exp_cpu, atol, rtol)
        rounded = _rounded_match(act_cpu, exp_cpu, close)
        if rounded is not None:
            # Passes as the expected rounded to the actual dtype, as in _verify's verdict.
            close = close | rounded
        tensors["absdiff"] = absdiff
        finite = absdiff[absdiff.isfinite()]
        # A failing element with a NaN or infinity among its inputs. Two finite inputs are no
        # such mismatch, even where their difference overflows.
        nonfinite_mismatch = int((~close & ~(act_cpu.isfinite() & exp_cpu.isfinite())).sum())
        max_abserr = (float("inf") if bool(absdiff.isinf().any()) else
                      float(finite.max()) if finite.numel() else float("nan"))
        meta.update({
            "n": exp_cpu.numel(),
            # Elements outside atol/rtol, NaN and infinity mismatches included.
            "n_failing": int((~close).sum()),
            "n_nonfinite_mismatch": nonfinite_mismatch,
            "max_abserr": float("inf") if nonfinite_mismatch else max_abserr,
            # Over the finite differences.
            "mean_abserr": float(finite.double().mean()) if finite.numel() else float("nan"),
        })
        if not minimal:
            # Relative error is defined for nonzero references only: NaN where the reference is
            # zero, and n_zero_ref_diff counts the differences there. float64, so a float32
            # ratio cannot overflow.
            abs64 = absdiff.to(torch.float64)
            ref_mag = exp_cpu.to(torch.float64).abs()
            zero_ref = ref_mag == 0
            reldiff = torch.where(zero_ref, torch.full_like(abs64, float("nan")), abs64 / ref_mag)
            tensors["reldiff"] = reldiff
            defined = reldiff[~reldiff.isnan()]
            meta["max_relerr"] = (float("inf") if nonfinite_mismatch else
                                  float(defined.max()) if defined.numel() else float("nan"))
            meta["n_zero_ref_diff"] = int((zero_ref & (absdiff != 0)).sum())
        groups.append((name, tensors, meta))
    return groups


def dump_diff(path, expected, actual, names=None, inputs=None,
              mode=None, atol=1e-5, rtol=1e-5):
    """Write expected, actual (each in its own dtype), absdiff, reldiff and stats per output
    (``output_0/``, ...) to ``.h5`` or ``.pt``. ``inputs`` (list, dict or NamedInputs) are
    prepended with stats; ``mode="min"`` keeps only outputs failing allclose at ``atol``/``rtol``
    or that could not be compared."""
    ext = os.path.splitext(path)[1].lower()
    groups = _build_diff(expected, actual, names, minimal=(mode == "min"),
                         atol=atol, rtol=rtol)

    if mode == "min":
        groups = [(name, tensors, meta) for name, tensors, meta in groups
                  if "error" in meta or meta["n_failing"] > 0]

    if mode != "min":
        for _name, tensors, meta in groups:
            for prefix in ("expected", "actual"):
                if prefix in tensors:
                    stats = _tensor_stats(tensors[prefix])
                    for k, v in stats.items():
                        meta[f"{prefix}_{k}"] = v
    if inputs is not None:
        input_groups = _build_input_groups(inputs)
        groups = input_groups + groups

    if ext in _PT_EXTS:
        _dump_diff_pt(path, groups)
    else:
        _dump_diff_h5(path, groups)


def _tensor_stats(t_cpu):
    """Summary stats of a CPU tensor; an integer's min and max keep their exact value."""
    if t_cpu.numel() == 0:
        return {"numel": 0}
    f = t_cpu.to(torch.float64)
    if t_cpu.is_floating_point():
        lo, hi = float(f.min()), float(f.max())
    else:
        values = t_cpu.numpy()
        lo, hi = values.min().item(), values.max().item()
    return {
        "min": lo,
        "max": hi,
        "mean": float(f.mean()),
        "std": float(f.std()),
        "absmax": float(f.abs().max()),
        "nan_count": int(f.isnan().sum()),
        "inf_count": int(f.isinf().sum()),
    }


def _build_input_groups(inputs):
    """Dump groups for the inputs, with stats."""
    groups = []

    def _add(name, t):
        t_cpu = t.detach().cpu()
        meta = {"shape": list(t.shape), "dtype": str(t.dtype)}
        meta.update(_tensor_stats(t_cpu))
        groups.append((name, {"_flat": t_cpu}, meta))

    if isinstance(inputs, (list, tuple)):
        for i, t in enumerate(inputs):
            if isinstance(t, torch.Tensor):
                _add(f"input_{i}", t)
    elif isinstance(inputs, dict):
        for key, t in inputs.items():
            if isinstance(t, torch.Tensor):
                _add(f"input_{key}", t)
    elif hasattr(inputs, '_fields') or hasattr(inputs, '__dict__'):
        items = (inputs.__dict__.items()
                 if hasattr(inputs, '__dict__') else {})
        for key, t in items:
            if isinstance(t, torch.Tensor):
                _add(f"input_{key}", t)
    return groups


def _h5_array(t):
    """``(numpy array, torch dtype name)`` for an HDF5 dataset. NumPy has no bfloat16 or float8, so
    those widen to float32 exactly and the ``torch_dtype`` attr names them, as _save_h5 writes."""
    try:
        return t.numpy(), str(t.dtype)
    except TypeError:
        return t.to(torch.float32).numpy(), str(t.dtype)


def _dump_diff_h5(path, groups):
    # Atomic, 0600 and not flushed, as _save_h5 writes.
    import h5py
    from rsi_core.io import atomic_path
    with atomic_path(path, create_mode=0o600, fsync=False) as tmp_path:
        with h5py.File(tmp_path, "w") as f:
            for name, tensors, meta in groups:
                if "_flat" in tensors:
                    # A single tensor is a dataset, not a group.
                    data, torch_dtype = _h5_array(tensors["_flat"])
                    ds = f.create_dataset(name, data=data)
                    ds.attrs["torch_dtype"] = torch_dtype
                    for k, v in meta.items():
                        ds.attrs[k] = v
                else:
                    g = f.create_group(name)
                    for k, v in tensors.items():
                        data, torch_dtype = _h5_array(v)
                        g.create_dataset(k, data=data).attrs["torch_dtype"] = torch_dtype
                    for k, v in meta.items():
                        g.attrs[k] = v


def _dump_diff_pt(path, groups):
    # Atomic, with a pinned pickle_protocol=2 (see _save_pt).
    from rsi_core.io import atomic_path
    data = {}
    for name, tensors, meta in groups:
        if "_flat" in tensors:
            data[name] = tensors["_flat"]
        else:
            data[name] = {**tensors, **meta}
    with atomic_path(path, create_mode=0o600, fsync=False) as tmp_path:
        torch.save(data, tmp_path, pickle_protocol=2)
