"""Input generation and session helpers for run_cubin@1 (one_off_run): inputs from JSON specs
(random, special, raw bytes, staged files, transforms), the kernel scratch size and the
KernelSession. Never imports or runs user Python."""
from __future__ import annotations

import sys
import base64
import math
import os
from typing import Any

from kerneltools import quantize
from ._per_kernel import check_source_func_names
from .launch_plan import validate_plan
from .locality import exec_session_kwargs


_MAX_BATCH_ITEMS = 64
_MAX_INPUTS = 32
_MAX_CASES = 256
_MAX_SCRATCH_MIB = 4096
_MAX_DIM_EXTENT = 1 << 20  # KernelScope's author gate: 2^20, not 1e6
_MAX_INPUT_BYTES = 2 * 1024 * 1024 * 1024
# ``distribution:"file"``: exact bytes from the task-store volume (default root in lockstep with
# modal_shared.TASK_STORE_MOUNT). Paths are relative, under ``<root>/staging/``, and re-validated
# here because run_cubin inputs arrive unvalidated. The env var overrides the root per call.
_FILE_INPUT_ROOT_ENV = "KBOX_ONE_OFF_FILE_ROOT"
_FILE_INPUT_DEFAULT_ROOT = "/var/kbox-task-store"
_FILE_INPUT_SUBDIR = "staging"
_MAX_FILE_INPUT_PATH_CHARS = 512


def _kernel_source_from_payload(payload: dict[str, Any]) -> Any:
    if payload.get("cubins_b64") is not None:
        cubins = payload["cubins_b64"]
        if not isinstance(cubins, list) or not cubins:
            raise ValueError("cubins_b64 must be a non-empty list")
        return [base64.b64decode(item) for item in cubins]
    source = payload.get("kernel_source")
    if isinstance(source, str):
        return source
    if isinstance(source, list) and source and all(
            isinstance(item, str) for item in source):
        return list(source)
    raise ValueError("kernel_source must be a non-empty str or list[str]")


def _coerce_scratch(raw: Any, *, label: str = "kernel_scratch_mib") -> int:
    if raw is None:
        return 0
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be an integer MiB value, got bool")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer MiB value") from exc
    if value < 0 or value > _MAX_SCRATCH_MIB:
        raise ValueError(
            f"{label} must be in [0, {_MAX_SCRATCH_MIB}], got {value}")
    return value


# Name -> (torch dtype attribute, bytes per element), torch-free so the router checks inputs at
# submit time against the same table.
_INPUT_DTYPES = {
    "bf16": ("bfloat16", 2), "bfloat16": ("bfloat16", 2),
    "f16": ("float16", 2), "float16": ("float16", 2), "half": ("float16", 2),
    "f32": ("float32", 4), "float32": ("float32", 4), "float": ("float32", 4),
    "f64": ("float64", 8), "float64": ("float64", 8),
    "i8": ("int8", 1), "int8": ("int8", 1),
    "u8": ("uint8", 1), "uint8": ("uint8", 1),
    "i16": ("int16", 2), "int16": ("int16", 2),
    "i32": ("int32", 4), "int32": ("int32", 4),
    "i64": ("int64", 8), "int64": ("int64", 8),
    "bool": ("bool", 1),
}
_INPUT_DISTRIBUTIONS = ("randn", "normal", "special", "uniform", "rand",
                        "zeros", "ones", "arange", "randint", "bernoulli",
                        "raw", "file")


def _input_dtype(raw: Any, *, label: str = "input") -> tuple[str, int]:
    try:
        return _INPUT_DTYPES[str(raw).lower()]
    except KeyError:
        raise ValueError(
            f"unsupported input dtype {raw!r} ({label}.dtype: pick one of "
            f"{sorted(_INPUT_DTYPES)})") from None


def check_input_spec(spec: Any, dims: dict[str, int], *,
                     label: str) -> tuple[str, tuple[int, ...]]:
    """The torch-free request checks of one input spec (known dtype and distribution, valid
    shape, under the per-input cap) -> ``(torch dtype attribute, shape)``. The worker and the
    router (mcp/validate.py, dims {}) both run it, so both say the same words."""
    if not isinstance(spec, dict):
        raise ValueError(
            f"{label} must be an input spec object {{dtype, shape, "
            f"distribution?, ...}}, got {type(spec).__name__}; e.g. "
            "{'dtype': 'float32', 'shape': [4096], 'distribution': 'randn'}")
    attr, itemsize = _input_dtype(spec.get("dtype", "float32"), label=label)
    shape = _shape_from_spec(spec.get("shape"), dims, label=label)
    nbytes = int(math.prod(shape)) * itemsize
    if nbytes > _MAX_INPUT_BYTES:
        raise ValueError(_input_over_cap_words(label, nbytes))
    dist = str(spec.get("distribution", "randn")).lower()
    if dist not in _INPUT_DISTRIBUTIONS:
        raise ValueError(
            f"unsupported input distribution {dist!r} ({label}.distribution: "
            f"pick one of {list(_INPUT_DISTRIBUTIONS)})")
    if dist in _RANGE_DEFAULTS:
        _check_range(spec, dist, label=label)
    if dist == "file":
        # The text rule here, so a returns/ or absolute path refuses at submit.
        check_staged_path(spec.get("path"), label=label)
    return attr, shape


def _input_over_cap_words(label: str, nbytes: int) -> str:
    """The refusal of an over-cap input, naming what carries a larger buffer: one
    contiguous matrix cannot be split, but a run_cubin output with role "input" can
    (outputs share a larger total)."""
    from .one_off_run import _max_total_output_bytes  # torch-free; lazy to break a cycle
    total = _max_total_output_bytes()
    total_words = (f"{total >> 30} GiB" if total % (1 << 30) == 0
                   else f"{total >> 20} MiB")
    return (
        f"{label} requests {nbytes} bytes, exceeds per-input cap "
        f"{_MAX_INPUT_BYTES} (2 GiB, per input). One larger buffer goes in "
        f"as an output with role \"input\" and a seed made on the worker, "
        f"e.g. {{\"spec\": \"uint8;n=<count>\", \"role\": \"input\", "
        f"\"seed\": {{\"pattern\": \"randbytes\"}}, \"return\": "
        f"{{\"mode\": \"none\"}}}} (or {{\"fill\": \"zeros\"}}, or another "
        f"seed pattern), passed to the kernel as {{\"ptr\": \"output\", "
        f"\"idx\": j}}: the outputs of one item may total "
        f"{total_words} (kbox_help('run_cubin.outputs') "
        f"has the seed forms). Or use a smaller shape")


_RANGE_DEFAULTS = {"rand": (-1.0, 1.0), "uniform": (-1.0, 1.0),
                   "randint": (0, 10)}


def _check_range(spec: dict, dist: str, *, label: str) -> None:
    """``low``/``high``: finite, low < high. ``lo``/``hi`` would be ignored, so they refuse."""
    head = f"{label}: distribution {dist!r} "
    wrong = sorted(k for k in ("lo", "hi") if k in spec)
    if wrong:
        raise ValueError(
            f"{head}takes 'low' and 'high', not {wrong} (those are the "
            "output seed-pattern names); e.g. {'low': 0, 'high': 1}")
    vals = []
    for key, default in zip(("low", "high"), _RANGE_DEFAULTS[dist]):
        v = spec.get(key, default)
        try:
            ok = (not isinstance(v, bool) and isinstance(v, (int, float))
                  and math.isfinite(v))
        except OverflowError:    # a JSON int beyond float range
            raise ValueError(
                f"{head}{key} must be a finite number, got an integer "
                f"of {v.bit_length()} bits (beyond float range)") from None
        if not ok:
            raise ValueError(f"{head}{key} must be a finite number, got {v!r}")
        vals.append(int(v) if dist == "randint" else float(v))
    if not vals[0] < vals[1]:
        raise ValueError(
            f"{head}needs low < high, got low={spec.get('low', _RANGE_DEFAULTS[dist][0])!r} "
            f"high={spec.get('high', _RANGE_DEFAULTS[dist][1])!r} (the draw "
            "is [low, high))")


def _shape_from_spec(shape_spec: Any, dims: dict[str, int], *,
                     label: str = "input") -> tuple[int, ...]:
    """A spec's ``shape`` as extents; torch-free, so the router refuses at submit
    with the worker's ``dims``."""
    if not isinstance(shape_spec, list) or not shape_spec:
        raise ValueError("input shape must be a non-empty list")
    out = []
    for item in shape_spec:
        if isinstance(item, bool):
            raise ValueError("input shape entries must not be bool")
        if isinstance(item, int):
            value = int(item)
        elif isinstance(item, str):
            if item not in dims:
                raise ValueError(f"shape references unknown dim {item!r}")
            value = int(dims[item])
        else:
            raise ValueError(
                f"input shape entries must be int or dim name, got "
                f"{type(item).__name__}")
        if value < 1:
            raise ValueError(f"input shape entries must be positive, got {value}")
        if value > _MAX_DIM_EXTENT:
            # Named by the key the caller wrote; KernelScope's re-stage regexes match only the path
            # and 'not found on the task-store volume'.
            raise ValueError(
                f"input shape entries must be <= {_MAX_DIM_EXTENT}, got {value} "
                f"({label}.shape {shape_spec}: the limit is per dimension; "
                f"a shape such as [{_MAX_DIM_EXTENT // 64}, "
                f"{_MAX_DIM_EXTENT // 64}] is fine)")
        out.append(value)
    return tuple(out)


def _input_nbytes(torch, dtype, shape: tuple[int, ...]) -> int:
    return int(math.prod(shape)) * int(dtype.itemsize)


def check_staged_path(path: Any, *, label: str, field: str = "path") -> str:
    """The disk-free text rule of a staged path (relative, no empty, '.' or '..' segments, under
    ``staging/``), run by the router on every path-bearing field and first by the worker.
    ``field`` is the caller's key ('path' or 'file'). Returns ``path``."""
    if not isinstance(path, str) or not path:
        if field == "path":
            raise ValueError(
                f"{label}: distribution 'file' requires a non-empty relative "
                f"'path' (e.g. '{_FILE_INPUT_SUBDIR}/weights.bin')")
        raise ValueError(
            f"{label}.{field} must be a non-empty relative path (e.g. "
            f"'{_FILE_INPUT_SUBDIR}/blob-<sha256>.bin')")
    if len(path) > _MAX_FILE_INPUT_PATH_CHARS:
        raise ValueError(
            f"{label}.{field} too long: {len(path)} chars "
            f"(max {_MAX_FILE_INPUT_PATH_CHARS})")
    if "\x00" in path or "\\" in path:
        raise ValueError(f"{label}.{field} contains forbidden characters")
    if path.startswith("/"):
        raise ValueError(
            f"{label}.{field} must be relative to the task-store volume "
            f"(e.g. '{_FILE_INPUT_SUBDIR}/weights.bin'), not absolute")
    segments = path.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        raise ValueError(
            f"{label}.{field} must not contain empty, '.' or '..' segments")
    if segments[0] != _FILE_INPUT_SUBDIR or len(segments) < 2:
        # Named by the key the caller wrote (see above).
        msg = (f"{label}.{field} must name a file under '{_FILE_INPUT_SUBDIR}/', "
               f"got {path!r}")
        if segments[0] == "returns":
            msg += (f"; a run reads staged files only. promote_blob "
                    f"{{file: {path!r}}} copies a returns/ blob to "
                    f"{_FILE_INPUT_SUBDIR}/ on the server (no download); "
                    "name the staging/ path it gives")
        else:
            msg += "; stage_blob uploads a file there"
        raise ValueError(msg)
    return path


def _resolve_file_input_path(path: Any, *, label: str,
                             field: str = "path") -> str:
    """Validate and resolve a ``distribution:"file"`` path, fail-closed: the text rule, then the
    realpath must stay inside staging (no symlink escapes). The authoritative gate. A refusal
    names the path as the client sent it (staging_owner.public_path), not the owner directory the
    router moved it into."""
    check_staged_path(path, label=label, field=field)
    from .staging_owner import is_blob_name, public_path
    shown = public_path(path)
    root = os.environ.get(_FILE_INPUT_ROOT_ENV) or _FILE_INPUT_DEFAULT_ROOT
    staging_root = os.path.realpath(os.path.join(root, _FILE_INPUT_SUBDIR))
    if not os.path.isdir(staging_root):
        raise ValueError(
            f"{label}: file-input staging dir {staging_root!r} is not "
            "available on this evaluator (task-store volume not mounted? "
            f"locally, point {_FILE_INPUT_ROOT_ENV} at a root containing "
            f"'{_FILE_INPUT_SUBDIR}/')")
    resolved = os.path.realpath(os.path.join(root, path))
    if not resolved.startswith(staging_root + os.sep):
        raise ValueError(
            f"{label}.{field} {shown!r} escapes '{_FILE_INPUT_SUBDIR}/' after "
            "symlink resolution — refusing")
    if not os.path.isfile(resolved):
        # a blob's name resolves in the caller's own directory, which only stage_blob fills
        how = ("a shared copy that aged out of the staging cache; ask whoever gave you the path "
               "to share it again (share_blob)" if shown.startswith("staging/share-") else
               "evicted from the staging cache, or never staged by this client; stage it again "
               "with stage_blob" if is_blob_name(shown) else
               f"upload with: modal volume put kbox-task-store <local> {shown}")
        raise ValueError(
            f"{label}.{field} {shown!r} not found on the task-store volume ({how})")
    return resolved


def _fill_special_values(torch, tensor) -> None:
    flat = tensor.flatten()
    if flat.numel() == 0:
        return
    if tensor.dtype.is_floating_point:
        values = [0.0, -0.0, 1.0, -1.0, float("inf"), -float("inf"),
                  float("nan")]
    elif tensor.dtype == torch.bool:
        values = [False, True]
    else:
        info = torch.iinfo(tensor.dtype)
        values = [0, 1, -1 if info.min < 0 else info.max, info.min, info.max]
    for i, value in enumerate(values[:flat.numel()]):
        flat[i] = value


def _resolve_input_transform(spec: dict[str, Any], *, index: int):
    """Validate ``spec['transform']`` against the spec it applies to -> its canonical form or
    None. run_cubin forwards specs verbatim, so a transform on "raw"/"file" (which exist to be
    bit-exact) refuses here, as does one on "special" (quantizing inf/NaN measures nothing).
    ``"transform": null`` means none, so a case override can switch one off."""
    raw = spec.get("transform")
    if raw is None:
        return None
    canon = quantize.normalize_transform(raw, label=f"input[{index}].transform")
    dist = str(spec.get("distribution", "randn")).lower()
    if dist in quantize.FORBIDDEN_DISTRIBUTIONS:
        raise ValueError(
            f"input[{index}]: distribution {dist!r} cannot carry a "
            f"'transform' ({quantize.describe_transform(canon)}). 'raw'/"
            "'file' are EXACT caller bytes — transforming them would destroy "
            "the bit-exactness they exist for; 'special' deliberately seeds "
            "inf/NaN. This can happen when a case override sets the "
            "distribution over a base input that had a transform; drop one "
            "of them (a case override may set \"transform\": null)")
    return canon


def _transform_echo_fields(echo: "list | None") -> dict[str, Any]:
    """The transform echo as its two top-level result keys, always present: a result without
    them comes from a pre-transform worker that ran untransformed data. ``run_cubin_result@1``
    uses the same location, and one dict feeds every site (tests/test_input_transform.py)."""
    return {"inputs_transform": echo if echo is not None else [],
            "input_transform_schema": quantize.TRANSFORM_SCHEMA}


def _generate_input(torch, spec: dict[str, Any], dims: dict[str, int],
                    *, seed: int, index: int, device: str = "cuda",
                    applied: "list | None" = None, dropped=None):
    """Materialize one input and apply its optional ``transform``, here in the one generator
    seam so run, repeat and reference get identical bytes. ``applied`` collects the echo: the
    canonical transform applied (or None) per input. ``dropped``, when given, is called with the
    untransformed tensor that a transform replaced or failed on, before its memory is freed."""
    canon = _resolve_input_transform(spec, index=index)
    out = _synthesize_input(torch, spec, dims, seed=seed, index=index,
                            device=device)
    if canon is not None:
        plain = out
        try:
            out = quantize.apply_transform(plain, canon)
        finally:
            if dropped is not None and out is plain and sys.exc_info()[0] is not None:
                dropped(plain)
        if dropped is not None and out is not plain:
            dropped(plain)
    if applied is not None:
        applied.append(canon)
    return out


def _synthesize_input(torch, spec: dict[str, Any], dims: dict[str, int],
                      *, seed: int, index: int, device: str = "cuda"):
    attr, shape = check_input_spec(spec, dims, label=f"inputs[{index}]")
    dtype = getattr(torch, attr)
    dist = str(spec.get("distribution", "randn")).lower()
    # The authoring composer passes "cpu" for GPU-less hosts; cpu and cuda generators differ per
    # seed, but authored datasets store the exact bytes.

    if dist == "raw":
        # Exact caller bytes: the decoded count must equal the dtype/shape count exactly, never
        # padded or truncated (the bit-exact path for SASS-edit reruns). Specs arrive unvalidated,
        # so a stray synthesis key refuses loudly.
        stray = sorted(k for k in ("low", "high", "mean", "std", "p", "seed")
                      if k in spec)
        if stray:
            raise ValueError(
                f"input[{index}]: distribution 'raw' cannot be combined "
                f"with synthesis key(s) {stray} (raw inputs are exact "
                "bytes; nothing is synthesized) — drop the key from the "
                "input spec")
        if "path" in spec:
            raise ValueError(
                f"input[{index}]: distribution 'raw' carries exact bytes "
                "in 'data_b64'; 'path' is only valid with distribution "
                "'file'")
        raw_b64 = spec.get("data_b64")
        if not isinstance(raw_b64, str) or not raw_b64:
            raise ValueError(
                f"input[{index}]: distribution 'raw' requires a non-empty "
                "base64 string in 'data_b64'")
        try:
            raw = base64.b64decode(raw_b64, validate=True)
        except Exception as exc:
            raise ValueError(
                f"input[{index}].data_b64: invalid base64: {exc}") from exc
        expected = _input_nbytes(torch, dtype, shape)
        if len(raw) != expected:
            raise ValueError(
                f"input[{index}].data_b64 decodes to {len(raw)} bytes, but "
                f"dtype/shape require exactly {expected} bytes")
        flat = torch.frombuffer(bytearray(raw), dtype=dtype)
        return flat.reshape(shape).to(device)

    if dist == "file":
        # Exact bytes from the task-store volume, the large sibling of 'raw' with the same
        # discipline; the size cap already ran. The authoritative gate.
        stray = sorted(k for k in ("low", "high", "mean", "std", "p", "seed")
                       if k in spec)
        if stray:
            raise ValueError(
                f"input[{index}]: distribution 'file' cannot be combined "
                f"with synthesis key(s) {stray} (file inputs are exact "
                "bytes; nothing is synthesized)")
        if "data_b64" in spec:
            raise ValueError(
                f"input[{index}]: distribution 'file' reads bytes from "
                "'path'; 'data_b64' is only valid with distribution 'raw'")
        resolved = _resolve_file_input_path(
            spec.get("path"), label=f"input[{index}]")
        from .staging_owner import public_path
        shown = public_path(spec.get("path"))
        expected = _input_nbytes(torch, dtype, shape)
        actual = os.path.getsize(resolved)
        if actual != expected:
            raise ValueError(
                f"input[{index}].path {shown!r} is {actual} "
                f"bytes, but dtype/shape require exactly {expected} bytes "
                "(file inputs are never padded or truncated)")
        with open(resolved, "rb") as fh:
            data = fh.read(expected + 1)
        if len(data) != expected:
            raise ValueError(
                f"input[{index}].path {shown!r} changed size "
                f"during read ({len(data)} != {expected} bytes)")
        flat = torch.frombuffer(bytearray(data), dtype=dtype)
        return flat.reshape(shape).to(device)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 104729 * int(index))

    if dist in {"randn", "normal", "special"}:
        mean = float(spec.get("mean", 0.0))
        std = float(spec.get("std", 1.0))
        data = torch.randn(shape, device=device, generator=gen,
                           dtype=torch.float32)
        data = data * std + mean
        out = data.to(dtype)
        if dist == "special":
            _fill_special_values(torch, out)
        return out
    if dist in {"uniform", "rand"}:
        low = float(spec.get("low", -1.0))
        high = float(spec.get("high", 1.0))
        data = torch.empty(shape, device=device, dtype=torch.float32)
        data.uniform_(low, high, generator=gen)
        return data.to(dtype)
    if dist == "zeros":
        return torch.zeros(shape, device=device, dtype=dtype)
    if dist == "ones":
        return torch.ones(shape, device=device, dtype=dtype)
    if dist == "arange":
        total = math.prod(shape)
        data = torch.arange(total, device=device, dtype=torch.float32)
        return data.reshape(shape).to(dtype)
    if dist == "randint":
        low = int(spec.get("low", 0))
        high = int(spec.get("high", 10))
        if high <= low:
            raise ValueError("randint input spec requires high > low")
        if dtype.is_floating_point:
            return torch.randint(
                low, high, shape, device=device, generator=gen,
                dtype=torch.int64).to(dtype)
        return torch.randint(
            low, high, shape, device=device, generator=gen, dtype=dtype)
    if dist == "bernoulli":
        p = float(spec.get("p", spec.get("mean", 0.5)))
        data = torch.rand(shape, device=device, generator=gen) < p
        return data if dtype == torch.bool else data.to(dtype)
    raise ValueError(f"unsupported input distribution {dist!r}")


def _pool_ok() -> bool:
    """Whether any pool's worker may serve the session: not under the deploy-wide sanitizer, which
    sanitizes a pooled worker too but force-kills it on retirement before the tool writes its
    summary."""
    from . import run_sanitizer
    return not run_sanitizer.deploy_wide()


def default_pool_for(payload, *, pool_ok=None):
    """The container's worker pool when a session built for ``payload`` takes its worker from it,
    else None. A payload that needs a worker spawned under something the pool's plain workers lack
    skips it: a ``sanitizer``, a ``coredump`` or an ``exec_side`` (a green context on one locality
    domain). A batch asks this before it runs (``one_off_run._evaluate_grouped``), when the
    per-item sanitizer and coredump scopes are not open yet, so their payload fields count too."""
    from . import _run_coredump, run_sanitizer
    from ._worker_pool import default_worker_pool
    if pool_ok is None:
        pool_ok = _pool_ok()
    if (not pool_ok or payload.get("sanitizer")
            or payload.get("coredump") or payload.get("exec_side") is not None
            or run_sanitizer.active() is not None
            or _run_coredump.active() is not None):
        return None
    return default_worker_pool()


def takes_pooled_worker(payload) -> bool:
    """Whether a session built for ``payload`` would check its worker out of the container's
    pool: ``default_pool_for``, and a device count the pool's workers were made for (dev.py's
    _pool_for_count). An ``auto`` count or a plan that does not parse says no, so a batch never
    starts a worker for a session that may not take it."""
    pool = default_pool_for(payload) if isinstance(payload, dict) else None
    if pool is None:
        return False
    from kerneltools.launch_limits import resolve_gpu_count
    try:
        count = resolve_gpu_count(payload.get("plan"))
    except Exception:                                    # noqa: BLE001 — the session refuses it
        return False
    return count == getattr(pool, "gpu_count", 1)


def _build_session(KernelSession, payload: dict[str, Any], *,
                   kernel_source: Any, plan: dict[str, Any],
                   outputs: Any, defines: Any, func_names: Any,
                   kernel_scratch_mib: int, timeout: float | None,
                   math: str | None = None):
    validate_plan(plan)
    if payload.get("cubins_b64") is None \
            and payload.get("kernel_source") is not None:
        # The router runs the same check at submit time.
        check_source_func_names(kernel_source, func_names)
    kwargs = {
        "kernel_source": kernel_source,
        "outputs": outputs,
        "defines": defines,
        "func_name": func_names,
        "kernel_scratch_mib": kernel_scratch_mib,
    }
    from kerneltools.launch_limits import resolve_gpu_count
    count = resolve_gpu_count(plan)
    if count == "auto":
        import torch
        count = resolve_gpu_count(plan, available=torch.cuda.device_count())
    if count > 1:
        kwargs["gpu_count"] = count
    if math is not None:
        kwargs["math"] = math
    if timeout is not None:
        kwargs["timeout"] = timeout
    # Adopt the container's worker pool (a warm TrustedGpu's @modal.enter) so a clean worker is
    # checked out instead of spawned; never with profile_ncu. Payloads needing a worker spawned
    # under something the pool's plain workers lack skip it: a ``sanitizer``, or a pooled worker
    # would return an empty report ("no errors" must never look like "never ran").
    from . import run_sanitizer
    san = run_sanitizer.active()
    # A ``coredump`` payload needs the driver's coredump env, or a fault writes no core.
    from . import _run_coredump
    core = _run_coredump.active()
    # ``exec_side`` needs a private worker whose context is a green context on that domain
    kwargs.update(exec_session_kwargs(payload))
    pool_ok = _pool_ok() and payload.get("exec_side") is None
    pool = default_pool_for(payload, pool_ok=pool_ok)
    if pool is not None:
        kwargs["worker_pool"] = pool
    if (pool_ok and "worker_pool" not in kwargs and not payload.get("sanitizer")
            and san is None and core is None):
        # LocalGPU reserves are keyed by the exact child env; outside its scope this is an inert
        # lookup.
        from ._local_worker_pool import get_pool
        pool = get_pool()
        if pool is not None:
            kwargs["worker_pool"] = pool
    # On a ContextVar, not the environment (see run_sanitizer).
    if san is not None:
        kwargs["worker_sanitizer"] = san
    if core is not None:
        kwargs["worker_coredump"] = core
    session = KernelSession(**kwargs)
    if resolve_gpu_count(plan) == "auto":
        session._report_gpu_count = True     # the echo names the count the server chose
    return session

