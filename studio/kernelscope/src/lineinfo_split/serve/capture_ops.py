"""Exact direct-SASS capture for a selected immutable cubin version."""
from __future__ import annotations

import hashlib
import os
import time
from typing import Optional, Tuple


from .. import crossval
from ..crossval import normalize_sass_vtrace
from ..trace import _kernel_params, deterministic_input_model
from ..versions import is_slim, resolve_snapshot, resource_path, slim_refusal
from .validate import (
    _OpConfig, _atomic_output, _check_launch_bounds, _dim, _ms,
    _relpath_error, _safe_dir_chain, _sanitize_name, _kernel_part,
)

_CLASSES = ("gpr", "ur", "pred", "none")
_MAX_SLOTS = 4096


def _request_classes(value) -> Tuple[tuple, str | None]:
    if value is None:
        return _CLASSES, None
    if not isinstance(value, list) or not value:
        return (), "'classes' must be a non-empty list"
    if any(not isinstance(item, str) or item not in _CLASSES for item in value):
        return (), f"'classes' entries must be in {list(_CLASSES)}"
    if len(value) != len(set(value)):
        return (), "'classes' must not contain duplicates"
    return tuple(value), None


def _materialize_sources(artifact: dict, root: str) -> list[str]:
    """Frozen original sources, for signature-only launch inference."""
    candidates = []
    for pos, item in enumerate(artifact.get("files") or []):
        if not isinstance(item, dict):
            continue
        rel = item.get("path")
        source = item.get("orig_source")
        if not isinstance(source, str):
            source = item.get("source")
        if not isinstance(rel, str) or _relpath_error(rel) or \
                not isinstance(source, str):
            continue
        parts = rel.replace("\\", "/").split("/")
        parent = _safe_dir_chain(root, tuple(parts[:-1])) if parts[:-1] else root
        if parent is None:
            continue
        path = os.path.join(parent, parts[-1])
        with _atomic_output(path) as fh:
            fh.write(source)
        candidates.append(path)
    if not candidates and isinstance(artifact.get("orig_source"), str):
        path = os.path.join(root, "frozen.cu")
        with _atomic_output(path) as fh:
            fh.write(artifact["orig_source"])
        candidates.append(path)
    return candidates


SASS_CAPTURE_KEYS = frozenset({"version", "kernel", "grid", "block", "max_slots",
                               "classes", "gpu_type"})


def _op_sass_capture(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """POST /api/sass_capture: capture one exact immutable version's cubin."""
    return _sass_capture(cfg, body)


def _sass_capture(cfg: _OpConfig, body: dict,
                  own_root: Optional[str] = None) -> Tuple[int, dict]:
    """The capture, working under ``own_root`` when given, else under the work dir's
    ``captures/<version>/<kernel>``."""
    token = body.get("version")
    if not isinstance(token, str) or not token:
        return 400, {
            "ok": False, "stage": "request",
            "error": "missing 'version' immutable id/alias",
        }
    # a capture names no kernel: an alias names its own kernel's build, a version id its one build
    version, artifact = resolve_snapshot(cfg.data_dir, token, kernel=None)
    if version is None:
        return 404, {
            "ok": False, "stage": "resolve", "code": "unknown_version",
            "error": f"unknown immutable version {token!r}",
        }
    if artifact is None and is_slim(version):
        return slim_refusal(version)        # its listing is built again first (versions.slim)
    if artifact is None:
        return 409, {
            "ok": False, "stage": "resolve",
            "error": "immutable version resources failed integrity validation",
        }
    if artifact.get("origin") == "import":
        # the launch is inferred from CUDA source, and an import's source is Python
        from .import_ops import imported_refusal
        return imported_refusal(
            str(artifact.get("kernel") or token), artifact.get("import") or {},
            "sass_capture (it infers the launch from the CUDA source)",
            hint="run {name, function} replays an imported kernel's "
                 "captured launch (import_launch stores one); sass_capture cannot yet")
    resources = version.get("resources") or {}
    # the trace belongs to the kernel whose version it measured, and goes with that kernel
    from .. import captures
    owner = captures.version_kernel(version)
    if not owner:
        return 409, {
            "ok": False, "stage": "resolve", "code": "version_without_kernel",
            "error": f"version {token!r} names no kernel it was built from, so its trace "
                     "would belong to no kernel"}
    cubin_rel = resources.get("cubin")
    cubin_sha = (version.get("hashes") or {}).get("cubin_sha256")
    if not isinstance(cubin_rel, str) or not cubin_sha:
        return 409, {
            "ok": False, "stage": "resolve",
            "error": "this version has no byte-exact frozen cubin to capture",
        }
    cubin_path = resource_path(cfg.data_dir, version, "cubin")
    data_root = os.path.realpath(cfg.data_dir)
    try:
        confined = (cubin_path is not None
                    and os.path.commonpath((data_root, cubin_path)) == data_root)
    except ValueError:
        confined = False
    if not confined or not os.path.isfile(cubin_path):
        return 409, {
            "ok": False, "stage": "resolve",
            "error": "frozen cubin resource is missing or unsafe",
        }
    from .patches import frozen_version_gate
    gate = frozen_version_gate(cfg, version, action="sass_trace")
    if gate is not None:
        return gate

    functions = list((version.get("target") or {}).get("functions") or [])
    kernel = body.get("kernel")
    if kernel is None and len(functions) == 1:
        kernel = functions[0]
    if not isinstance(kernel, str) or kernel not in functions:
        return 400, {
            "ok": False, "stage": "request",
            "error": ("'kernel' must name a function in the immutable version"
                      if functions else "immutable version has no functions"),
            "functions": functions,
        }
    try:
        grid = _dim(body.get("grid"), (1, 1, 1))
        block = _dim(body.get("block"), (32, 1, 1))
    except (TypeError, ValueError) as exc:
        return 400, {"ok": False, "stage": "request", "error": str(exc)}
    why = _check_launch_bounds(grid, block)
    if why:
        return 400, {"ok": False, "stage": "request", "error": why}
    # an unsent grid or block runs the built-in default, said first in the reply
    from .run import default_launch_block, note_default_launch
    note_default_launch(default_launch_block(
        str(token), kernel, {}, {"grid": body.get("grid"), "block": body.get("block"),
                                 "shmem": 0}, grid, block, 0,
        layers="this request (a frozen version has no plan or stored launch)"))
    max_slots = body.get("max_slots", 512)
    if isinstance(max_slots, bool) or not isinstance(max_slots, int) or \
            not 1 <= max_slots <= _MAX_SLOTS:
        return 400, {
            "ok": False, "stage": "request",
            "error": f"'max_slots' must be an integer in [1, {_MAX_SLOTS}]",
        }
    classes, class_error = _request_classes(body.get("classes"))
    if class_error:
        return 400, {"ok": False, "stage": "request", "error": class_error}
    # the frozen cubin targets one arch and does not JIT: pick a GPU that loads it
    from .run import validated_gpu_type
    gpu_type, gt_err = validated_gpu_type(body, cfg, cubin_path=cubin_path)
    if gt_err is not None:
        return gt_err
    # the capture runs on the KernelBox boundary (crossval._run_vtrace), never here
    available, reason = crossval.available()
    if not available:
        return 200, {
            "ok": False, "stage": "unavailable", "error": reason,
            "version_id": version["id"], "kernel": kernel,
        }

    root = own_root if own_root is not None else _safe_dir_chain(
        cfg.workdir, ("captures", _sanitize_name(version["id"]),
                      _kernel_part(kernel)))
    if root is None:
        return 200, {
            "ok": False, "stage": "persist",
            "error": "capture work directory is unsafe",
        }
    source_root = _safe_dir_chain(root, ("source",))
    # never reuse sass_vtrace's result.pkl dir: a worker failing early would feed stale bytes
    run_root = _safe_dir_chain(root, (f"run-{time.time_ns():x}",))
    if source_root is None or run_root is None:
        return 200, {
            "ok": False, "stage": "persist",
            "error": "capture work directory is unsafe",
        }
    source_paths = _materialize_sources(artifact, source_root)
    # parsed as the version was built: its tree's include dirs in their order, its defines
    from ..launch.records import recorded_defines
    from .buildmemo import tree_search_dirs
    build = version.get("build") or {}
    includes = [os.path.normpath(os.path.join(source_root, d)) for d in tree_search_dirs(build)]
    defines = recorded_defines(build)
    kw = {"defines": defines} if defines else {}
    params = None
    for source_path in source_paths:
        params = _kernel_params(source_path, kernel, includes, **kw)
        if params is not None:
            break
    if params is None:
        return 200, {
            "ok": False, "stage": "launch-spec",
            "error": "kernel signature is not inferable from frozen sources",
            "version_id": version["id"], "kernel": kernel,
        }
    why = crossval.tensor_map_refusal(params)
    if why is not None:
        return 200, {
            "ok": False, "stage": "launch-spec", "code": "tensor_map_no_plan",
            "error": why, "version_id": version["id"], "kernel": kernel,
        }
    # host-built seed bytes cap: each buffer holds one element per launched thread
    why = crossval._seed_refusal(params, kernel, grid, block)
    if why is not None:
        return 200, {
            "ok": False, "stage": "launch-spec", "code": "seed_bytes_over_cap",
            "error": why, "version_id": version["id"], "kernel": kernel,
        }
    spec = crossval._build_launch_spec(
        params, kernel, grid, block, run_root)
    if spec is None:
        return 200, {
            "ok": False, "stage": "launch-spec",
            "error": "unsupported parameter type or no observable output buffer",
            "version_id": version["id"], "kernel": kernel,
        }

    # The snapshot check hashed the file, but later readers would read it again:
    # read once, hold it to the snapshot's sha, and capture from this copy.
    try:
        with open(cubin_path, "rb") as f:
            frozen = f.read()
    except OSError:
        frozen = None
    if frozen is None or hashlib.sha256(frozen).hexdigest() != cubin_sha:
        return 409, {
            "ok": False, "stage": "resolve", "code": "reference_changed",
            "error": (f"Capture another version: the frozen cubin of "
                      f"{token!r} on disk is not the one its snapshot names, "
                      "so this capture did not start."),
            "version_id": version["id"], "kernel": kernel,
        }
    cubin_path = os.path.join(run_root, "frozen.cubin")
    with open(cubin_path, "wb") as f:
        f.write(frozen)

    t0 = time.monotonic()
    arch = (version.get("target") or {}).get("arch") or cfg.arch
    try:
        raw = crossval._run_vtrace(
            cubin_path, spec, run_root, max_slots=max_slots, classes=classes,
            arch=arch, gpu_type=gpu_type)
    except crossval.VtraceUnsupported as exc:
        # by design (kernel shape, dump over the cap): named, calm
        return 200, {
            "ok": False, "stage": "unavailable", "error": str(exc),
            "version_id": version["id"], "kernel": kernel,
            "elapsed_ms": _ms(t0),
        }
    except Exception as exc:
        return 200, {
            "ok": False, "stage": "capture",
            "error": f"{type(exc).__name__}: {exc}",
            "version_id": version["id"], "kernel": kernel,
            "elapsed_ms": _ms(t0),
        }
    wave = normalize_sass_vtrace(
        raw, kernel=kernel, arch=arch,
        grid=grid, block=block, max_slots=max_slots, classes=classes)
    wave["execution"] = raw.get("execution")
    wave.update({
        "version_id": version["id"],
        "artifact_sha256": (version.get("hashes") or {}).get("artifact_sha256"),
        "source_sha256": (version.get("hashes") or {}).get("source_sha256"),
        "input_model": deterministic_input_model(params),
        "captured_cubin_sha256": cubin_sha,
        "version_attachment": {
            "status": "exact-frozen-cubin", "version_id": version["id"],
            "captured_cubin_sha256": cubin_sha,
        },
    })
    trace_id, filename = captures.publish_sass_trace(
        cfg.data_dir, wave, f"{_sanitize_name(version['id'])}__{_kernel_part(kernel)}",
        source="capture", kernel=owner,
        catalog={"version_id": version["id"], "kernel": kernel,
                 "captured_cubin_sha256": cubin_sha})
    return 200, {
        "ok": True, "stage": "done", "version_id": version["id"],
        "trace_id": trace_id, "file": filename, "kernel": kernel,
        "coverage": wave.get("coverage"), "fidelity": wave.get("fidelity"),
        "elapsed_ms": _ms(t0),
    }
