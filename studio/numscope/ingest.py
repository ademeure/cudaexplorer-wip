"""Ingest (candidate, reference) output bundles from disk and compare them with
compare_outputs. Per side: .h5 (every /tensors dataset via tg_opdump's
decode; bf16/fp8 arrive as exact float32 with their true dtype passed as the
grid; a file without datasets is refused, since an empty bundle would compare
as zero outputs), .npz ({name: array}) or .npy (one array). One artifact can
hold both sides via candidate_keys/reference_keys; an optional third bundle
supplies aligned input axes. The MCP submit_plan returns only scalar metrics,
so the kernelbox side must dump the tensors (e.g. via the H5 path).
"""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import Any, Sequence
import zipfile
import zlib

import numpy as np

from numscope.outputs import InputBundleError, MultiOutputReport, compare_outputs


class MissingDumpReader(ImportError):
    """The optional TorchGraph dump reader is not installed."""


def _h5_module():
    import h5py

    # Non-portable TorchGraph dumps can use Blosc2. Register its filters
    # in this reader even when nothing has called tg_opdump.open.
    with suppress(ImportError):
        import hdf5plugin  # noqa: F401
    return h5py


def compare_files(
    candidate: str | Path,
    reference: str | Path,
    *,
    op: str | None = None,
    names: Sequence[str] | None = None,
    candidate_keys: Sequence[str] | None = None,
    reference_keys: Sequence[str] | None = None,
    inputs: str | Path | None = None,
    input_keys: Sequence[str] | None = None,
    dtypes: Any | None = None,
    floors: Sequence[str] | None = None,
) -> MultiOutputReport:
    """Load candidate + reference output bundles from disk and compare them.

    When both key lists are supplied they are paired positionally. ``names``
    may provide the resulting output names; otherwise matching
    ``candidate_<name>``/``reference_<name>`` prefixes are stripped, identical
    keys are preserved, and unrelated key pairs become ``outN``.
    """
    cand, cand_dt = _load_typed(candidate, candidate_keys or names)
    ref, _ref_dt = _load_typed(reference, reference_keys or names)
    if not cand or not ref:
        raise InputBundleError(f"{candidate if not cand else reference} contains no outputs to compare.")
    if candidate_keys is not None and reference_keys is not None:
        cand_keys, ref_keys = list(candidate_keys), list(reference_keys)
        if len(cand_keys) != len(ref_keys):
            raise ValueError(
                "candidate_keys and reference_keys must have the same length"
            )
        if names is not None:
            paired_names = [str(name) for name in names]
            if len(paired_names) != len(cand_keys):
                raise ValueError(
                    "names must have the same length as candidate_keys and "
                    "reference_keys"
                )
        else:
            paired_names = [
                _paired_key_name(cand_key, ref_key, i)
                for i, (cand_key, ref_key) in enumerate(zip(cand_keys, ref_keys))
            ]
        if len(set(paired_names)) != len(paired_names):
            raise ValueError(f"paired output names are not unique: {paired_names}")
        cand = {name: cand[key] for name, key in zip(paired_names, cand_keys)}
        ref = {name: ref[key] for name, key in zip(paired_names, ref_keys)}
        cand_dt = {name: cand_dt[key] for name, key
                   in zip(paired_names, cand_keys) if key in cand_dt}
    if dtypes is None and cand_dt:
        # bf16/fp8 arrive as float32; the true grid
        # comes from the file (an explicit dtypes wins).
        dtypes = cand_dt
    in_bundle = load_bundle(inputs, input_keys) if inputs is not None else None
    # Dtype hints from loaded tensors flow through compare_outputs' inference.
    return compare_outputs(
        {k: v for k, v in cand.items()},
        {k: v for k, v in ref.items()},
        op=op or Path(str(candidate)).stem,
        dtypes=dtypes,
        floors=floors,
        inputs=in_bundle,
    )


def _studio_pair(data, name, side):
    """Names like out_y can belong to inputs, so use the recorded parameter and role."""
    import json

    try:
        rows = json.loads(data.attrs["buffer_manifest"])
        outputs = [row for row in rows if row["role"] == "output"]
        matches = [row["param"] for row in outputs if row["name"] == name]
        names = [str(row["name"]) for row in outputs]
    except (ValueError, KeyError, TypeError) as exc:
        raise InputBundleError("This run is missing a readable output manifest.") from exc
    if len(matches) != 1 or type(matches[0]) is not int:
        raise InputBundleError(f"Can't identify one output {name!r}. Saved outputs: {', '.join(names) or 'none'}.")
    by_role = {}
    for ds in data.values():
        if ds is None or not hasattr(ds, "dtype") or "gpu" in ds.attrs:
            continue
        role = ds.attrs.get("role")
        if ds.attrs.get("param") == matches[0] and role in ("output", side):
            if role in by_role:
                raise InputBundleError(f"The run has multiple {role} datasets for {name!r}.")
            by_role[role] = ds
    if "output" not in by_role:
        raise InputBundleError(f"This run has no saved values for {name!r}.")
    if side not in by_role:
        hint = "a plan with expected values" if side == "expected" else "comparison enabled"
        raise InputBundleError(f"No {side}_{name} in this run. Choose a run with {hint}.")
    return by_role["output"], by_role[side]


def compare_studio_run(path: str | Path, name: str, *, expected: bool = False) -> MultiOutputReport:
    """Compare the common prefix saved in a KernelScope run with its reference or plan.

    A full readback can extend just the output. Count only the elements actually present
    on both sides. The report describes the saved values, independent of the run verdict.
    """
    try:
        h5py = _h5_module()
    except ImportError as exc:
        raise InputBundleError(
            "Reading a KernelScope run needs the h5 extra. From the checkout use "
            "uv run --with-editable './studio/numscope[h5]' numscope studio FILE OUTPUT."
        ) from exc

    if not name or "/" in name:
        raise InputBundleError("Give the output name without its out_ prefix, for example y.")
    side = "expected" if expected else "ref"
    with h5py.File(path, "r") as data:
        if data.attrs.get("convention") != "kscope-run@2":
            raise InputBundleError("Choose the .h5 file downloaded from H5 Explorer for a KernelScope run.")
        result, ref = _studio_pair(data, name, side)
        if "set_row" in ref.attrs:
            raise InputBundleError("The plan specifies a set of acceptable rows, not a pointwise reference.")
        elem = result.attrs.get("elem")
        storage = {"bf16": "float32", "f16": "float16", "f32": "float32", "f64": "float64",
                   **{p + str(n): kind + str(n) for n in (8, 16, 32, 64)
                      for p, kind in (("i", "int"), ("u", "uint"))}}
        # A plan can store signed int64 values for an unsigned buffer.
        # compare_exact handles both signs without rounding through float64.
        integral = result.dtype.kind in "iu" and ref.dtype.kind in "iu"
        floating = result.dtype.kind == ref.dtype.kind == "f" and ref.dtype.itemsize >= result.dtype.itemsize
        if not isinstance(elem, str) or storage.get(elem) != result.dtype.name or not (integral or floating):
            raise InputBundleError(f"Unsupported stored types for {name!r}: {elem}, {result.dtype}, {ref.dtype}.")
        for key in ("param", "count", "elem"):
            if key not in result.attrs or result.attrs[key] != ref.attrs.get(key):
                raise InputBundleError(f"Saved {name!r} and its {side} disagree about {key}.")
        count = result.attrs.get("count")
        for ds in (result, ref):
            if (not isinstance(count, (np.integer, int))
                    or not ds.size or ds.size > count or ds.attrs.get("read_back") != ds.size):
                raise InputBundleError(f"Expected a nonempty run comparison with matching counts for {name!r}.")
        n = min(result.size, ref.size)
        if result.shape != ref.shape and (result.size == ref.size or any(
                ds.size < count and ds.ndim != 1 for ds in (result, ref))):
            raise InputBundleError(f"The saved shapes for {name!r} do not line up.")
        def saved(ds):
            if ds.size == n:
                return ds[()] if result.shape == ref.shape else ds[()].reshape(-1)
            if ds.ndim == 1:
                return ds[:n]
            # The output has a complete shape, but its saved reference is a prefix.
            stride = ds.size // ds.shape[0]
            return ds[:(n + stride - 1) // stride].reshape(-1)[:n]

        candidate, reference = saved(result), saved(ref)
    label = "plan" if expected else "reference"
    op = f"KernelScope vs {label} · {n:,} of {count:,} values"
    dtype = "bfloat16" if elem == "bf16" else None
    report = compare_outputs({name: candidate}, {name: reference}, op=op, dtypes=dtype)
    report.meta["studio"] = {"compared": int(n), "count": int(count), "partial": bool(n < count),
                             "against": label}
    return report


def _paired_key_name(candidate_key: str, reference_key: str, index: int) -> str:
    """Canonical output name for one explicitly paired bundle-key pair."""
    candidate_key, reference_key = str(candidate_key), str(reference_key)
    if candidate_key == reference_key:
        return candidate_key
    candidate_prefix, reference_prefix = "candidate_", "reference_"
    if (candidate_key.startswith(candidate_prefix)
            and reference_key.startswith(reference_prefix)):
        candidate_suffix = candidate_key[len(candidate_prefix):]
        reference_suffix = reference_key[len(reference_prefix):]
        if candidate_suffix and candidate_suffix == reference_suffix:
            return candidate_suffix
    return f"out{index}"


def load_bundle(path: str | Path, keys: Sequence[str] | None = None) -> dict[str, Any]:
    """Load an output bundle (dict of name -> tensor/array) from .h5/.npz/.npy."""
    return _load_typed(path, keys)[0]


# What numpy raises for a .npy or .npz it cannot parse, whether np.load opens it or a .npz
# member is read later. A corrupt deflated member raises zlib.error, an encrypted member
# RuntimeError, and a member in a compression method zipfile lacks NotImplementedError, which is a
# RuntimeError.
_NUMPY_READ_ERRORS = (ValueError, EOFError, zipfile.BadZipFile, TypeError, zlib.error, RuntimeError)


def _load_numpy(path: Path, *, expect_archive: bool) -> Any:
    try:
        loaded = np.load(path, allow_pickle=False)
    except _NUMPY_READ_ERRORS as e:
        raise InputBundleError(f"{path}: {e}") from e
    is_npz = isinstance(loaded, np.lib.npyio.NpzFile)
    if expect_archive and not is_npz:
        raise InputBundleError(f"{path}: expected .npz archive, got {type(loaded).__name__}")
    if not expect_archive and is_npz:
        loaded.close()
        raise InputBundleError(f"{path}: expected .npy array, got .npz archive")
    return loaded


def _load_typed(path: str | Path, keys: Sequence[str] | None
                ) -> tuple[dict[str, Any], dict[str, str]]:
    """-> (bundle, {name: true float dtype}) for the outputs whose numpy
    array cannot carry their dtype (bf16, fp8)."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".h5", ".hdf5"):
        try:
            return _load_h5(p, keys)
        except ValueError as e:
            raise InputBundleError(str(e)) from e
    if suf == ".npz":
        with _load_numpy(p, expect_archive=True) as z:
            ks = list(keys) if keys else list(z.files)
            try:
                return {k: z[k] for k in ks}, {}    # members are read here, not by np.load
            except _NUMPY_READ_ERRORS as e:
                raise InputBundleError(f"{p}: {e}") from e
    if suf == ".npy":
        return {(keys[0] if keys else "out0"): _load_numpy(p, expect_archive=False)}, {}
    raise InputBundleError(f"unsupported bundle extension {suf!r} (want .h5/.npz/.npy)")


def _native_bfloat16(ds) -> bool:
    """True when HDF5 dataset ``ds`` stores native 2-byte bfloat16 (sign=15, exp=7/8, mant=0/7, ebias=127)."""
    from h5py import h5t
    t = ds.id.get_type()
    if t.get_class() != h5t.FLOAT or t.get_size() != 2:
        return False
    return tuple(t.get_fields()) + (t.get_ebias(),) == (15, 7, 8, 0, 7, 127)


def _load_h5(path: Path, keys: Sequence[str] | None
             ) -> tuple[dict[str, Any], dict[str, str]]:
    try:
        h5py = _h5_module()
        from tg_opdump import decode
    except ImportError as e:
        if e.name not in ("h5py", "tg_opdump"):
            raise
        raise MissingDumpReader(
            "reading .h5 needs h5py and tg_opdump installed; tg_opdump ships in the "
            "torchgraph project of this repository, so install that project from its "
            "path (`pip install -e torchgraph`, which brings h5py too)"
        ) from e

    out: dict[str, Any] = {}
    hints: dict[str, str] = {}
    with h5py.File(path, "r") as f:
        if f.attrs.get("convention") == "kscope-run@2":
            raise InputBundleError(
                f"{path} is a KernelScope run. Use numscope studio FILE OUTPUT, for example numscope studio run.h5 y."
            )
        grp = f.get("tensors")
        if not isinstance(grp, h5py.Group):
            raise ValueError(f"{path}: no tensors/ group, so no outputs to "
                             "compare (want a torchgraph tensor dump)")
        ks = list(keys) if keys else list(grp.keys())
        if not ks:
            raise ValueError(f"{path}: tensors/ holds no datasets")
        for k in ks:
            if k not in grp:
                raise ValueError(
                    f"{path}: tensors/{k!r} not found (available: {sorted(grp.keys())})"
                )
            ds = grp[k]
            if not isinstance(ds, h5py.Dataset):
                raise InputBundleError(f"{path}: expected a dataset at tensors/{k}")
            vals, true = decode(ds[()], ds.attrs)
            if "torch_dtype" not in ds.attrs and true == str(vals.dtype) and _native_bfloat16(ds):
                true = "bfloat16"
            if str(vals.dtype) != true:
                hints[k] = true
            out[k] = vals
    return out, hints
