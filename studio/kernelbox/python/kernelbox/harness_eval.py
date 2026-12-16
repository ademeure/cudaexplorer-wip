"""The GPU side of ``run_harness@1``: evaluate a posted iterate-style harness.

Posted Python runs only in a fresh single-use, network-blocked Modal GPU
container (``HarnessGpuEvaluator``), never in the MCP container or locally:
``LocalGPU`` has no ``run_harness_batch`` as the backstop.
``validate_harness_payload`` is the one call safe in the MCP container; it
never imports the posted code. ``kernel_mode()`` plans in the isolated no-GPU
planner subprocess even on the GPU container. Each batch item is staged,
evaluated and cleaned up on its own, so one failure never sinks its siblings.
"""
from __future__ import annotations

import base64
import contextlib
import ctypes
import errno
import functools
import hashlib
import io
import json
import os
import pwd
import resource
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import traceback
import zlib
from typing import Any

HARNESS_KIND = "run_harness@1"
HARNESS_RESULT_KIND = "run_harness_result@1"

# Bound at import, before posted code can rebind them: Modal unpickles the
# container's reply in the router, so a rebound json.dumps returning an object
# would run that object's __reduce__ in the MCP server (docs/HARNESS_SECURITY.md).
_dumps = json.dumps
_os_exit = os._exit
_POPEN_CLASS = subprocess.Popen


def _result_str(result) -> str:
    """``result`` as a plain ``str`` whatever posted code did; never raises."""
    try:
        s = _dumps(result)
        if type(s) is str:
            return s
    except BaseException:                                # noqa: BLE001
        pass
    return ('{"kind": "run_harness_result@1", "ok": false, "passed": null, '
            '"error": "the harness result could not be serialized safely", '
            '"error_type": "RuntimeError", "mode": "run_harness_error"}')

_MAX_TEST_SOURCE_BYTES = 256 * 1024
_MAX_KERNEL_MODE_BYTES = 256 * 1024
_MAX_FILES = 32
# zlib ratios reach ~1000:1, so the cap applies during decompression.
_MAX_FILE_DECODED_BYTES = 48 * 1024 * 1024
_MAX_FILES_TOTAL_DECODED_BYTES = 48 * 1024 * 1024
_MAX_FILE_NAME_LEN = 200
_MAX_FILE_DEPTH = 4
#: files a harness may hand back (return_files): 2 MiB is 2.7 MiB as base64, so a 12 MiB plan_bundle
#: and the rest of the result still fit the router's 16 MiB harness result cap (_gpu_client)
_MAX_RETURN_FILES = 8
_MAX_RETURN_BYTES = 2 * 1024 * 1024
_MAX_PLAN_BUNDLE_BYTES = 12 * 1024 * 1024   # under the router's 16 MiB harness result cap (_gpu_client)
_MAX_HARNESS_PAYLOAD_BYTES = 96 * 1024 * 1024
_MAX_HARNESS_BATCH_ITEMS = 16
_MAX_ERROR_TEXT_CHARS = 16 * 1024
# The kept console tail: small enough that a normal ASCII result stays under
# result_spill's 8 KiB inline limit.
_CONSOLE_TAIL_BYTES = 3 * 1024

_MIN_EVAL_TIMEOUT_S = 1.0
_MAX_EVAL_TIMEOUT_S = 120.0
_DEFAULT_EVAL_TIMEOUT_S = 20.0

# Reserved: a posted aux file may not claim it.
_HARNESS_FILENAME = "harness_test.py"

_IMPERATIVE_PLAN_WHY = (
    "harness drives execution imperatively (run()); no declarative plan")


def _decode_file_blob(spec: dict, *, label: str) -> bytes:
    if not isinstance(spec, dict):
        raise ValueError(f"{label} must be a dict with 'data_b64'")
    data_b64 = spec.get("data_b64")
    if not isinstance(data_b64, str) or not data_b64:
        raise ValueError(f"{label}: requires a non-empty base64 'data_b64'")
    if len(data_b64) > (_MAX_FILE_DECODED_BYTES // 3 + 1) * 4:
        raise ValueError(
            f"{label}: encoded base64 too large ({len(data_b64)} bytes)")
    try:
        raw = base64.b64decode(data_b64, validate=True)
    except Exception as exc:
        raise ValueError(f"{label}: invalid base64: {exc}") from exc
    encoding = spec.get("encoding", "b64")
    if encoding == "zlib+b64":
        try:
            d = zlib.decompressobj()
            raw = d.decompress(raw, _MAX_FILE_DECODED_BYTES + 1)
        except zlib.error as exc:
            raise ValueError(f"{label}: zlib decompress failed: {exc}") from exc
        if len(raw) > _MAX_FILE_DECODED_BYTES or d.unconsumed_tail:
            raise ValueError(
                f"{label}: decompresses past the "
                f"{_MAX_FILE_DECODED_BYTES}-byte per-file cap")
        if not d.eof:
            raise ValueError(
                f"{label}: truncated zlib stream (no end-of-stream marker)")
    elif encoding != "b64":
        raise ValueError(
            f"{label}: unsupported encoding {encoding!r} "
            "(expected 'b64' or 'zlib+b64')")
    if len(raw) > _MAX_FILE_DECODED_BYTES:
        raise ValueError(
            f"{label}: {len(raw)} bytes exceeds the "
            f"{_MAX_FILE_DECODED_BYTES}-byte per-file cap")
    return raw


def _validate_file_name(name: Any, *, label: str) -> None:
    if not isinstance(name, str) or not name:
        raise ValueError(f"{label}: file names must be non-empty strings")
    if len(name) > _MAX_FILE_NAME_LEN:
        raise ValueError(
            f"{label}: file name too long ({len(name)} chars, "
            f"max {_MAX_FILE_NAME_LEN})")
    if any(not (0x20 <= ord(c) < 0x7F) for c in name):
        raise ValueError(
            f"{label}: file name must be printable ASCII, got {name!r}")
    if "\\" in name:
        raise ValueError(
            f"{label}: file name must use forward slashes, got {name!r}")
    if name.startswith("/"):
        raise ValueError(
            f"{label}: file name must be relative (no leading '/'), "
            f"got {name!r}")
    parts = name.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(
            f"{label}: file name must not contain empty, '.' or '..' "
            f"components, got {name!r}")
    if any(p == ".git" for p in parts):
        raise ValueError(
            f"{label}: '.git' path components are not allowed, got {name!r}")
    if len(parts) > _MAX_FILE_DEPTH:
        raise ValueError(
            f"{label}: file name too deep ({len(parts)} components, "
            f"max {_MAX_FILE_DEPTH}), got {name!r}")
    if name == _HARNESS_FILENAME:
        raise ValueError(
            f"{label}: {_HARNESS_FILENAME!r} is reserved for the posted "
            "test_source")


def _validate_benchmark(bench: Any, *, label: str) -> dict | None:
    if bench is None:
        return None
    if not isinstance(bench, dict):
        raise ValueError(f"{label}.benchmark must be a dict when provided")
    out: dict = {}
    for key in bench:
        if key not in ("warmup", "iters", "benchtime"):
            raise ValueError(
                f"{label}.benchmark.{key} is not honored by the iterate "
                "runtime (allowed: warmup, iters, benchtime)")
    for key, lo, hi in (("warmup", 0, 1000), ("iters", 1, 1_000_000)):
        v = bench.get(key)
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
                raise ValueError(
                    f"{label}.benchmark.{key} must be an int in [{lo}, {hi}]")
            out[key] = v
    benchtime = bench.get("benchtime")
    if benchtime is not None:
        if isinstance(benchtime, bool) \
                or not isinstance(benchtime, (int, float)) \
                or not 0 < float(benchtime) <= 10:
            raise ValueError(
                f"{label}.benchmark.benchtime must be in (0, 10] seconds")
        out["benchtime"] = float(benchtime)
    return out


def validate_harness_payload(payload: dict, *,
                             label: str = "run_harness") -> dict:
    """Validate and normalize a ``run_harness@1`` payload; raises ValueError
    naming the field. Safe in the MCP container: nothing posted is executed."""
    if not isinstance(payload, dict):
        raise ValueError(f"{label} payload must be a dict")

    test_source = payload.get("test_source")
    if not isinstance(test_source, str) or not test_source:
        raise ValueError(f"{label}.test_source must be a non-empty string")
    src_bytes = len(test_source.encode("utf-8"))
    if src_bytes > _MAX_TEST_SOURCE_BYTES:
        raise ValueError(
            f"{label}.test_source too large: {src_bytes} bytes "
            f"(max {_MAX_TEST_SOURCE_BYTES})")

    files_in = payload.get("files")
    files: dict[str, dict] = {}
    if files_in is not None:
        if not isinstance(files_in, dict):
            raise ValueError(f"{label}.files must be a dict of "
                             "name -> {data_b64, encoding}")
        if len(files_in) > _MAX_FILES:
            raise ValueError(
                f"{label}.files too many: {len(files_in)} > {_MAX_FILES}")
        total = 0
        for name, spec in files_in.items():
            _validate_file_name(name, label=f"{label}.files")
            raw = _decode_file_blob(spec, label=f"{label}.files[{name!r}]")
            total += len(raw)
            if total > _MAX_FILES_TOTAL_DECODED_BYTES:
                raise ValueError(
                    f"{label}.files decode to more than the "
                    f"{_MAX_FILES_TOTAL_DECODED_BYTES}-byte total cap")
            files[name] = {"data_b64": spec["data_b64"],
                           "encoding": spec.get("encoding", "b64")}

    kernel_mode_code = payload.get("kernel_mode_code")
    if kernel_mode_code is not None:
        if not isinstance(kernel_mode_code, str) or not kernel_mode_code:
            raise ValueError(
                f"{label}.kernel_mode_code must be a non-empty string "
                "when provided")
        kmc_bytes = len(kernel_mode_code.encode("utf-8"))
        if kmc_bytes > _MAX_KERNEL_MODE_BYTES:
            raise ValueError(
                f"{label}.kernel_mode_code too large: {kmc_bytes} bytes "
                f"(max {_MAX_KERNEL_MODE_BYTES})")

    wall_time = payload.get("wall_time", False)
    if not isinstance(wall_time, bool):
        raise ValueError(f"{label}.wall_time must be a bool")
    want_plan = payload.get("want_plan", False)
    if not isinstance(want_plan, bool):
        raise ValueError(f"{label}.want_plan must be a bool")
    return_files = payload.get("return_files")
    if return_files is not None:
        if not isinstance(return_files, list):
            raise ValueError(f"{label}.return_files must be a list of file names")
        if len(return_files) > _MAX_RETURN_FILES:
            raise ValueError(f"{label}.return_files too many: {len(return_files)} > "
                             f"{_MAX_RETURN_FILES}")
        for name in return_files:
            _validate_file_name(name, label=f"{label}.return_files")
        return_files = sorted(set(return_files)) or None

    eval_timeout_s = payload.get("eval_timeout_s")
    if eval_timeout_s is None:
        eval_timeout_f = _DEFAULT_EVAL_TIMEOUT_S
    else:
        if isinstance(eval_timeout_s, bool) \
                or not isinstance(eval_timeout_s, (int, float)):
            raise ValueError(f"{label}.eval_timeout_s must be a number")
        eval_timeout_f = max(_MIN_EVAL_TIMEOUT_S,
                             min(_MAX_EVAL_TIMEOUT_S, float(eval_timeout_s)))

    benchmark = _validate_benchmark(payload.get("benchmark"), label=label)

    return {
        "kind": HARNESS_KIND,
        "test_source": test_source,
        "files": files,
        "kernel_mode_code": kernel_mode_code,
        "wall_time": wall_time,
        "eval_timeout_s": eval_timeout_f,
        "benchmark": benchmark,
        "want_plan": want_plan,
        **({"return_files": return_files} if return_files else {}),
    }


def harness_payload_digest(payload: dict) -> dict:
    """The payload's identity by hash, for the router's provenance record."""
    def sha(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()
    files = []
    for name in sorted(payload.get("files") or {}):
        raw = _decode_file_blob(payload["files"][name], label=f"files[{name!r}]")
        files.append({"name": name, "bytes": len(raw), "sha256": sha(raw)})
    src = payload["test_source"].encode("utf-8")
    kmc = payload.get("kernel_mode_code")
    return {
        "test_source": {"bytes": len(src), "sha256": sha(src)},
        "kernel_mode_code": (None if kmc is None else
                             {"bytes": len(kmc.encode("utf-8")),
                              "sha256": sha(kmc.encode("utf-8"))}),
        "files": files,
        "wall_time": payload.get("wall_time"),
        "eval_timeout_s": payload.get("eval_timeout_s"),
        "benchmark": payload.get("benchmark"),
        "want_plan": payload.get("want_plan"),
        **({"return_files": payload["return_files"]} if payload.get("return_files") else {}),
    }


# Every result's ``security`` block.
_SECURITY = {"gpu_executes_user_python": True,
             "container": "single_use_restricted_modal_gpu"}


def _gpu_before_posted_code(timeout_s: float = 5.0) -> dict:
    """The GPU's name and uuid from nvidia-smi, read before posted code runs so
    failures carry it too. Not torch: a CUDA context here would predate the
    harness's init() environment. Never raises."""
    import shutil
    import subprocess
    gpu: dict = {"device_name": None, "uuid": None,
                 "read": "nvidia-smi, before the posted code ran"}
    try:
        exe = shutil.which("nvidia-smi")
        if not exe:
            raise ValueError("nvidia-smi not on PATH")
        proc = subprocess.run([exe, "--query-gpu=name,uuid", "--format=csv,noheader"],
                              stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=timeout_s)
        if proc.returncode:
            raise ValueError((proc.stderr or "nvidia-smi failed").strip()[-200:])
        rows = [r for r in proc.stdout.splitlines() if r.strip()]
        if len(rows) != 1:
            raise ValueError(f"{len(rows)} GPUs visible, expected 1")
        name, _, uid = rows[0].rpartition(",")
        gpu["device_name"] = name.strip()
        gpu["uuid"] = uid.strip().removeprefix("GPU-")
    except Exception as exc:                             # noqa: BLE001
        gpu["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return gpu




def _write_new_file(dest: str, data: bytes) -> None:
    """O_EXCL refuses any existing path, a planted (even dangling) symlink
    included."""
    fd = os.open(dest,
                 os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _stage_payload(payload: dict,
                   staging_root: str) -> tuple[list[str], dict[str, str]]:
    """Write the harness and decoded aux files; return ``(names, {sha256:
    name})``. A directory whose realpath escapes the root is refused."""
    real_root = os.path.realpath(staging_root)
    _write_new_file(os.path.join(staging_root, _HARNESS_FILENAME),
                    payload["test_source"].encode("utf-8"))
    staged: list[str] = []
    hashes: dict[str, str] = {}
    for name in sorted(payload.get("files") or {}):
        spec = payload["files"][name]
        data = _decode_file_blob(spec, label=f"files[{name!r}]")
        dest = os.path.join(staging_root, *name.split("/"))
        dirpath = os.path.dirname(dest)
        os.makedirs(dirpath, exist_ok=True)
        real_dir = os.path.realpath(dirpath)
        if real_dir != real_root \
                and not real_dir.startswith(real_root + os.sep):
            raise ValueError(
                f"files[{name!r}]: staging directory escapes the "
                "staging root (symlinked path component?)")
        _write_new_file(dest, data)
        staged.append(name)
        hashes.setdefault(hashlib.sha256(data).hexdigest(), name)
    return staged, hashes




def _build_capturing_isolated_runner(session, kernel_mode_path: str,
                                     capture: dict):
    """``_build_isolated_runner`` that also keeps the planner's wire-form steps
    in ``capture``, so a plan_bundle needs no second run of the posted code."""
    from .isolated_kernel_mode import (
        IsolatedKernelModeError,
        _deserialize_steps,
        _get_planner_daemon,
        _kernel_descriptors,
        _serialize_ptr,
        tensor_metadata,
    )
    from .runner_and_capture import iter_input_tensors

    steps_cache: dict = {}

    def _get_steps(tensor_inputs):
        norm_inputs, out_specs, n, _, _, _, _ = \
            session._resolve_inputs_and_outputs(tensor_inputs)
        key = (
            tuple((tuple(t.shape), t.dtype) for t in norm_inputs),
            tuple(out_specs),
            n,
        )
        cached = steps_cache.get(key)
        if cached is not None:
            return norm_inputs, cached
        session._ensure_persistent_layout(
            list(norm_inputs), out_specs, n,
            scratch_mib=session._user_scratch_mib)
        inputs_meta, outputs_meta = tensor_metadata(norm_inputs, out_specs)
        context = {
            "kernel_mode_path": os.path.abspath(kernel_mode_path),
            "kernels": _kernel_descriptors(session),
            "scratch_ptr": _serialize_ptr(session.scratch_ptr),
            "input_ptrs": [_serialize_ptr(p) for p in session.input_ptrs],
            "output_ptrs": [_serialize_ptr(p) for p in session.output_ptrs],
            "inputs_meta": inputs_meta,
            "outputs_meta": outputs_meta,
            "n": n,
        }
        reply = _get_planner_daemon().request(context, timeout=10.0)
        if reply.get("ok") is not True:
            raise IsolatedKernelModeError(
                reply.get("error", "isolated planner failed"))
        steps = _deserialize_steps(reply["steps"], session)
        # Last plan wins: only single-case harnesses are bundled.
        capture["wire_steps"] = reply["steps"]
        capture["norm_inputs"] = norm_inputs
        capture["out_specs"] = out_specs
        capture["n"] = n
        steps_cache[key] = steps
        return norm_inputs, steps

    def run_fn(run_inputs):
        tensor_inputs = iter_input_tensors(run_inputs)
        norm_inputs, steps = _get_steps(tensor_inputs)
        return session.run_steps(steps, *norm_inputs)

    def bench_fn(bench_inputs, warmup=10, iters=None, benchtime=None,
                 l2_flush=1, l2_flush_per_iter=1, l2_dirty=False,
                 wall_time=False):
        tensor_inputs = iter_input_tensors(bench_inputs)
        norm_inputs, steps = _get_steps(tensor_inputs)
        return session.benchmark_steps(
            steps, *norm_inputs, warmup=warmup, iters=iters,
            benchtime=benchtime, l2_flush=l2_flush,
            l2_flush_per_iter=l2_flush_per_iter,
            l2_dirty=l2_dirty, wall_time=wall_time,
            # time each launch from the staged inputs, not the last outputs
            refresh_inputs=True)

    return run_fn, bench_fn




def _torch_dtype_name(dt) -> str:
    return str(dt).replace("torch.", "")


def _encode_tensor_blob(t) -> dict:
    import torch
    flat = t.detach().reshape(-1).contiguous()
    raw = bytes(flat.view(torch.uint8).cpu().numpy())
    return {
        "dtype": _torch_dtype_name(t.dtype),
        "shape": list(t.shape),
        "data_b64": base64.b64encode(zlib.compress(raw, 6)).decode("ascii"),
        "encoding": "zlib+b64",
    }


def _collect_kernel_sources(session, staged_hashes: dict[str, str]) -> list:
    """Per-slot kind, function name, sha256, small CUDA source, and the staged
    file with the same sha256 (how KernelScope maps a slot to a posted file)."""
    sources = []
    for i, entry in enumerate(session._entries):
        rec: dict = {"index": i, "name": session._entry_func_name(i)}
        src = entry.get("kernel_source")
        kp = entry.get("kernel_path")
        data = None
        text = None
        if entry.get("triton_mode"):
            rec["kind"] = "triton"
        elif isinstance(src, (bytes, bytearray)):
            rec["kind"] = "cubin"
            data = bytes(src)
        elif isinstance(src, str):
            rec["kind"] = "cuda"
            text = src
            data = src.encode("utf-8")
        elif isinstance(kp, str) and os.path.isfile(kp):
            with open(kp, "rb") as f:
                data = f.read()
            if data[:4] == b"\x7fELF":
                rec["kind"] = "cubin"
            else:
                rec["kind"] = "cuda"
                text = data.decode("utf-8", errors="replace")
        else:
            rec["kind"] = "cuda"
        if data is not None:
            sha = hashlib.sha256(data).hexdigest()
            rec["sha256"] = sha
            match = staged_hashes.get(sha)
            if match is not None:
                rec["file"] = match
        if text is not None \
                and len(text.encode("utf-8")) <= _MAX_TEST_SOURCE_BYTES:
            rec["source"] = text
        sources.append(rec)
    return sources


def _compose_plan_bundle(*, wire_steps, input_tensors, expected, out_specs,
                         n, sources, atol, rtol, eval_timeout_s, math_flags=None):
    """``(bundle, None)`` or ``(None, why)``: the planner's wire steps, the
    encoded inputs and expected outputs, per-slot sources and a
    ``run_cubin_template`` with ``@slot:<i>`` cubin placeholders. Pure, so
    testable without a GPU."""
    import torch

    if not isinstance(expected, (list, tuple)) \
            or not all(isinstance(e, torch.Tensor) for e in expected):
        return None, ("expected outputs are not a flat tensor list; "
                      "cannot compose a declarative bundle")
    if len(expected) != len(out_specs):
        return None, (f"expected count {len(expected)} != output count "
                      f"{len(out_specs)}; cannot compose a declarative "
                      "bundle")

    # _ser_step omits 'params' on param-less steps, but validate_plan needs
    # the list for the template to compose into run_cubin@1.
    steps = []
    for s in wire_steps:
        s = dict(s)
        s.setdefault("params", [])
        steps.append(s)

    func_names = [rec.get("name") for rec in sources]
    if any(not isinstance(fn, str) or not fn for fn in func_names):
        return None, ("kernel function name unknown for at least one slot; "
                      "cannot compose a run_cubin-ready bundle")

    inputs_field = [_encode_tensor_blob(t) for t in input_tensors]
    expected_field = [_encode_tensor_blob(e) for e in expected]
    out_specs_field = [{"dtype": _torch_dtype_name(dt), "numel": int(cnt)}
                       for dt, cnt in out_specs]

    template_outputs = []
    for (dt, cnt), e in zip(out_specs, expected):
        e2 = e.detach().to(dt).reshape(-1)
        if int(e2.numel()) != int(cnt):
            return None, (
                f"expected numel {int(e2.numel())} != output numel "
                f"{int(cnt)}; cannot compose a run_cubin-ready bundle")
        blob = _encode_tensor_blob(e2)
        template_outputs.append({
            "spec": f"{_torch_dtype_name(dt)};n={int(cnt)}",
            "expected": {"data_b64": blob["data_b64"],
                         "encoding": "zlib+b64",
                         "atol": float(atol), "rtol": float(rtol)},
        })

    template: dict = {
        "plan": {"steps": steps},
        "outputs": template_outputs,
        "func_names": func_names,
        "n": int(n),
        # run_cubin@1 clamps its per-launch watchdog at 60s
        "eval_timeout_s": min(float(eval_timeout_s), 60.0),
    }
    if inputs_field:
        template["inputs"] = [dict(spec, distribution="raw")
                              for spec in inputs_field]
    if all(rec.get("kind") == "cuda" and isinstance(rec.get("source"), str)
           for rec in sources):
        template["kernel_source"] = [rec["source"] for rec in sources]
        # the worker compiles kernel_source with resolve_math(item math): fast unless the item
        # says ieee. The replay must build with the session's math (``math_flags``, None: fast)
        from rsi_core.mathmode import math_mismatch_warning, math_mode
        from .nvrtc import resolve_math
        if math_flags is not None and math_mismatch_warning(math_flags, resolve_math(None)):
            if math_mismatch_warning(math_flags, resolve_math("ieee")):
                return None, (f"the session's math ({' '.join(math_mode(math_flags)['flags'])}) "
                              "is neither fast nor ieee, the two a run_cubin@1 kernel_source "
                              "compile takes")
            template["math"] = "ieee"
    else:
        # run_cubin@1 takes cubins or kernel_source, not both: every slot is
        # a placeholder KernelScope fills with the cubin.
        template["cubins"] = [f"@slot:{rec['index']}" for rec in sources]

    bundle = {
        "steps": steps,
        "inputs": inputs_field,
        "expected": expected_field,
        "out_specs": out_specs_field,
        "n": int(n),
        "atol": float(atol),
        "rtol": float(rtol),
        "kernel_sources": sources,
        "run_cubin_template": template,
    }
    encoded = len(json.dumps(bundle))
    if encoded > _MAX_PLAN_BUNDLE_BYTES:
        return None, (f"plan_bundle encodes to {encoded} bytes "
                      f"(cap {_MAX_PLAN_BUNDLE_BYTES})")
    return bundle, None




def _capped(text: str) -> str:
    if len(text) > _MAX_ERROR_TEXT_CHARS:
        return text[:_MAX_ERROR_TEXT_CHARS] + " ... [kbox: truncated]"
    return text


def _capture_tool_output(callback, *args, tee=False, **kwargs):
    """Run ``callback`` capturing its output (ANSI stripped); ``tee`` also
    writes it to the stdout it replaced."""
    from ._output_parsers import _strip_ansi
    buf = io.StringIO()
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = buf
    sys.stderr = buf
    try:
        result = callback(*args, **kwargs)
    finally:
        sys.stdout, sys.stderr = orig_stdout, orig_stderr
        if tee:
            orig_stdout.write(buf.getvalue())
    return result, _strip_ansi(buf.getvalue())


class _ConsoleTail:
    """Total size and last ``_CONSOLE_TAIL_BYTES`` of what the harness printed,
    so a printing loop cannot grow the container's memory."""

    def __init__(self, cap: int = _CONSOLE_TAIL_BYTES):
        self._cap = cap
        self._tail = ""
        self._nbytes = 0

    def write(self, text: str) -> None:
        from ._output_parsers import _strip_ansi
        clean = _strip_ansi(text)
        self._nbytes += len(clean.encode("utf-8", "replace"))
        # a char is at least one byte, so the last cap chars hold the last cap bytes
        self._tail = (self._tail + clean)[-self._cap:]

    def stream(self, orig) -> "_ConsoleStream":
        return _ConsoleStream(self, orig)

    def block(self) -> dict:
        tail = self._tail.encode("utf-8", "replace")[-self._cap:]
        return {"text": tail.decode("utf-8", "ignore"),
                "bytes": self._nbytes,
                "truncated": self._nbytes > self._cap}


class _ConsoleStream(io.TextIOBase):
    """A console stand-in for sys.stdout/stderr whose fileno() is the real fd,
    so faulthandler and subprocess(stdout=sys.stdout) keep working."""

    def __init__(self, console: _ConsoleTail, orig):
        super().__init__()
        self._console = console
        self._orig = orig

    def writable(self) -> bool:
        return True

    def write(self, text) -> int:
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not "
                            f"{type(text).__name__}")
        self._console.write(text)
        return len(text)

    def fileno(self) -> int:
        return self._orig.fileno()

    @property
    def operator_stream(self):
        """Operator lines (scheduler load and timing) bypass the agent-facing
        console."""
        return getattr(self._orig, "operator_stream", None) or self._orig

    @property
    def encoding(self):
        return getattr(self._orig, "encoding", None) or "utf-8"


def _check_verdict(ok: bool, rt, case_oks: list, case_cover: list):
    """The result's ``passed``: False when a compared case failed, None when
    some output went uncompared, True only when every output of every case was
    compared and passed."""
    from ._verify import _compares_against
    if rt.suite is not None:
        refs = [exp for _name, _inputs, exp in rt.suite.cases]
    else:
        refs = [rt.expected]
    if not refs or len(case_oks) != len(refs):
        return None                      # a result per case, or unknown
    compares = [_compares_against(r) for r in refs]
    if any(c and not case_ok for c, case_ok in zip(compares, case_oks)):
        return False
    if not all(compares) or not ok or not all(case_oks):
        # some case compared nothing, or the check failed outside any case
        return None
    if len(case_cover) != len(refs) or not all(case_cover):
        return None                      # some returned output unchecked
    return True


def _close_kernel_session(session, label: str) -> None:
    """Best-effort KernelSession cleanup that never shadows the result."""
    close = getattr(session, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception as exc:
        print(f"[harness] {label}: session.close() failed: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)


def _kernel_count_of(source):
    if isinstance(source, (list, tuple)):
        return len(source)
    return 1 if source is not None else 0


# A fresh agent read a 463 us run() round trip as a 46 us kernel's time
# (study s8), so every benchmark says what it timed.

TIMED_PLAN = ("kernel launches only: the kernel_mode() plan, timed with "
              "worker CUDA events (its inputs staged again before each "
              "launch of the plan, outside the timed window)")
TIMED_REPLAY = ("kernel launches only: the launches run() made during the "
                "check, replayed and timed with worker CUDA events (other "
                "work inside run() is not timed; the inputs are staged again "
                "before each replay, outside the timed window)")


def _timed_replay(n_launches: int) -> str:
    """A replay stages the inputs once, while run() staged them per launch."""
    if n_launches <= 1:
        return TIMED_REPLAY
    return (f"{TIMED_REPLAY}. run() made {n_launches} launches and staged "
            "the inputs before each; one replay stages them once, so a "
            "launch that writes an input hands the next one the changed "
            "data. If one does, set bench_replay: false in the state to "
            "time the whole run() call instead")


def _round_trip(why: str) -> str:
    return ("run() call round trip, not the kernel alone: CUDA events around "
            "the whole Python run() call (worker IPC, input staging, the "
            f"output clear and the launch), because {why}")


def _with_timed(bench, timed: str):
    if isinstance(bench, dict):
        bench["timed"] = timed
    return bench


def _timed_as(bench_fn, timed: str):
    def _labeled(*args, **kwargs):
        return _with_timed(bench_fn(*args, **kwargs), timed)
    return _labeled


def _native_run_bench(run_fn, rt, session):
    from ._iter_helpers import (
        _WALL_FALLBACK_LABEL, _benchmark_run, _make_recording_run_fn,
        _replay_bench_run, _replay_unfit_reason)
    from .dev import KernelSession

    recorded: list = []
    if not isinstance(session, KernelSession):
        why = ("the harness has no KernelSession (no kernel, kernel_source "
               "or triton_kernel in the init state)")
    elif not rt.bench_replay:
        why = "the init state sets bench_replay: False"
    elif rt.suite is not None:
        why = "a suite harness does not record its launches"
    else:
        why = None
    verify_fn = run_fn
    if why is None and rt.bench:
        verify_fn = _make_recording_run_fn(run_fn, session, recorded)

    def bench_fn(bench_inputs, warmup=10, iters=None, benchtime=None,
                 l2_flush=None, l2_flush_per_iter=None, l2_dirty=False,
                 wall_time=False):
        reason = why
        if reason is None:
            reason = _replay_unfit_reason(recorded)
        if reason is None:
            # _replay_bench_run leaves an unset (None) flush out, so benchmark_steps' default holds
            result = _replay_bench_run(
                session, recorded, warmup=warmup, iters=iters, benchtime=benchtime,
                wall_time=wall_time, l2_flush=l2_flush, l2_flush_per_iter=l2_flush_per_iter,
                l2_dirty=l2_dirty)
            if result is not None:
                return _with_timed(result, _timed_replay(len(recorded)))
        return _with_timed(_benchmark_run(
            run_fn, bench_inputs, warmup=warmup, iters=iters,
            benchtime=benchtime, wall_time=wall_time,
            l2_flush=1 if l2_flush is None else l2_flush,
            l2_flush_per_iter=(1 if l2_flush_per_iter is None
                               else l2_flush_per_iter),
            l2_dirty=l2_dirty, label=_WALL_FALLBACK_LABEL),
            _round_trip(reason))
    return verify_fn, bench_fn


def _evaluate_staged(staging_root: str, payload: dict, timings: dict,
                     staged_names: list, staged_hashes: dict,
                     verdict: dict) -> dict:
    import torch

    from ._iter_helpers import _benchmark_run
    from ._output_parsers import _summarize_errors
    from .runner_and_capture import _candidate_file
    from ._worker_ipc import WorkerStartError
    from ._iter_runtime import IterDefaults, load_iter_runtime
    from .iterate import run_and_compare, run_suite
    from .one_off_run import gpu_provenance

    test_path = os.path.join(staging_root, _HARNESS_FILENAME)
    bench_over = payload.get("benchmark") or {}

    t_phase = time.monotonic()
    rt = load_iter_runtime(
        test_path, None,
        IterDefaults(atol=1e-5, rtol=1e-5, bench=True, wall_time=payload["wall_time"],
                     timeout=payload["eval_timeout_s"],
                     warmup=bench_over.get("warmup", 10), iters=bench_over.get("iters"),
                     benchtime=bench_over.get("benchtime")),
        require_entrypoint=False)
    session = rt.state.get("_session")
    mod = rt.mod
    kernel_mode_code = payload.get("kernel_mode_code")
    has_native_run = callable(getattr(mod, "run", None))
    has_file_kernel_mode = callable(getattr(mod, "kernel_mode", None))

    plan_capture: dict = {}
    cleanup_path = None
    try:
        if kernel_mode_code is not None:
            # a posted kernel_mode always plans in the isolated planner
            if session is None:
                raise RuntimeError(
                    "kernel_mode_code requires the harness to produce a "
                    "kernel-backed session ('kernel', 'kernel_source', or "
                    "'triton_kernel' in the init state)")
            candidate_path, cleanup_path = _candidate_file(
                kernel_mode_code=kernel_mode_code)
            run_fn, bench_fn = _build_capturing_isolated_runner(
                session, candidate_path, plan_capture)
            verify_fn, bench_fn = run_fn, _timed_as(bench_fn, TIMED_PLAN)
            entrypoint = "kernel_mode_override"
        elif has_file_kernel_mode:
            # the file's kernel_mode replaces run(), and is planned in the
            # isolated planner from the file path
            if session is None:
                raise RuntimeError(
                    "kernel_mode() requires the harness init state to "
                    "return 'kernel', 'kernel_source', or 'triton_kernel'")
            run_fn, bench_fn = _build_capturing_isolated_runner(
                session, test_path, plan_capture)
            verify_fn, bench_fn = run_fn, _timed_as(bench_fn, TIMED_PLAN)
            entrypoint = "kernel_mode"
        elif has_native_run:
            run_fn = rt.run_fn
            verify_fn, bench_fn = _native_run_bench(run_fn, rt, session)
            entrypoint = "run"
        else:
            raise RuntimeError(
                "harness must define run() or kernel_mode() "
                "(or pass kernel_mode_code)")
        timings["load_s"] = round(time.monotonic() - t_phase, 4)

        t_phase = time.monotonic()

        case_oks: list = []
        case_cover: list = []
        # A worker that never started is infrastructure, not a failed
        # compare: the guard stops later cases respawning, and it is
        # re-raised for the infra envelope (passed null).
        no_worker: list = []

        def _guarded(fn):
            def guarded(inputs):
                if no_worker:
                    raise no_worker[0]
                try:
                    return fn(inputs)
                except WorkerStartError as exc:
                    no_worker.append(exc)
                    raise
            return guarded

        def _run_correctness():
            if rt.suite is not None:
                return run_suite(_guarded(run_fn), rt.suite, rt.atol, rt.rtol,
                                 restore_inputs=rt.restore_inputs,
                                 case_results=case_oks, case_coverage=case_cover)
            res = run_and_compare(
                _guarded(verify_fn), rt.inputs, rt.expected, rt.atol, rt.rtol,
                restore_inputs=rt.restore_inputs, coverage=case_cover)
            case_oks.append(bool(res[0]))
            return res

        # the check's prints reach the result's console; the benchmark's do not
        (ok, _), correctness_output = _capture_tool_output(
            _run_correctness, tee=True)
        if no_worker:
            raise no_worker[0]
        verdict["passed"] = _check_verdict(ok, rt, case_oks, case_cover)
        error_log = _summarize_errors(correctness_output) if not ok else None
        timings["correctness_s"] = round(time.monotonic() - t_phase, 4)

        bench = None
        if ok and rt.bench:
            t_phase = time.monotonic()
            bench_kw = rt.bench_kwargs()

            def _run_benchmark():
                if rt.suite is not None:
                    if rt.bench_suite_per_case:
                        per_case = []
                        for name, case_inputs, _exp in rt.suite.cases:
                            bm = bench_fn(case_inputs, **bench_kw)
                            per_case.append({"name": name, "benchmark": bm})
                        return {"per_case": per_case}

                    all_inputs = [ci for _, ci, _ in rt.suite.cases]

                    def suite_run_fn(_unused):
                        for ci in all_inputs:
                            run_fn(ci)

                    return _with_timed(_benchmark_run(suite_run_fn, None, **bench_kw),
                                       _round_trip("a suite benchmark times every case's "
                                                   "run() call back to back"))

                return bench_fn(rt.inputs, **bench_kw)

            bench, _ = _capture_tool_output(_run_benchmark)
            timings["benchmark_s"] = round(time.monotonic() - t_phase, 4)

        _kernel_source = getattr(mod, "kernel_source", None)
        _triton_kernel = getattr(mod, "triton_kernel", None)
        _has_triton = _triton_kernel is not None
        result: dict = {
            "kind": HARNESS_RESULT_KIND,
            "ok": bool(ok),
            "passed": verdict["passed"],
            "benchmark": bench,
            "suite": rt.suite is not None,
            "suite_cases": (len(rt.suite)
                            if rt.suite is not None else None),
            "timings": timings,
            "mode": "run_harness",
            "entrypoint": entrypoint,
            "metadata": {
                "dsl": "triton" if _has_triton else None,
                "has_triton": _has_triton,
                "kernel_count": _kernel_count_of(
                    _triton_kernel if _has_triton else _kernel_source),
                "outputs": getattr(mod, "outputs",
                                   rt.state.get("outputs", 1)),
            },
            "gpu": gpu_provenance(torch),
            "staging": {"files": list(staged_names)},
            "security": dict(_SECURITY),
        }
        if error_log:
            result["error"] = _capped(error_log)

        if payload.get("want_plan"):
            if entrypoint == "run":
                result["plan_bundle"] = None
                result["plan_bundle_why"] = _IMPERATIVE_PLAN_WHY
            elif not plan_capture.get("wire_steps"):
                result["plan_bundle"] = None
                result["plan_bundle_why"] = (
                    "no plan captured (kernel_mode planning did not "
                    "complete)")
            elif rt.suite is not None:
                result["plan_bundle"] = None
                result["plan_bundle_why"] = (
                    "suite harnesses plan per-case; no single declarative "
                    "bundle")
            else:
                bundle, why = _compose_plan_bundle(
                    wire_steps=plan_capture["wire_steps"],
                    input_tensors=plan_capture["norm_inputs"],
                    expected=rt.expected,
                    out_specs=plan_capture["out_specs"],
                    n=plan_capture["n"],
                    sources=_collect_kernel_sources(session, staged_hashes),
                    atol=rt.atol, rtol=rt.rtol,
                    eval_timeout_s=payload["eval_timeout_s"],
                    math_flags=getattr(session, "_math_flags", None))
                result["plan_bundle"] = bundle
                if why is not None:
                    result["plan_bundle_why"] = why
        return result
    finally:
        _close_kernel_session(session, "run_harness")
        if cleanup_path is not None:
            try:
                os.unlink(cleanup_path)
            except OSError:
                pass


def _stamp_gpu_before(result: dict, gpu_before: dict) -> None:
    """A failure takes the GPU read before posted code; a success keeps its
    own and notes a uuid that changed."""
    gpu = result.get("gpu")
    if not isinstance(gpu, dict):
        result["gpu"] = dict(gpu_before)
        return
    before = gpu_before.get("uuid")
    after = str(gpu.get("uuid") or "").removeprefix("GPU-")
    if before and after != before:
        gpu["uuid_before_posted_code"] = before


def _plain_json(value) -> bool:
    try:
        json.dumps(value)
        return isinstance(value, dict)
    except (TypeError, ValueError):
        return False


def _scrub_staging_paths(result: dict, staging_root: str) -> dict:
    """Replace the staging dir (and its realpath) with '<staging>' throughout,
    so no container path leaks."""
    try:
        text = json.dumps(result)
    except (TypeError, ValueError) as exc:
        passed = result.get("passed")
        return {
            "kind": HARNESS_RESULT_KIND,
            "ok": False,
            "passed": passed if isinstance(passed, bool) else None,
            "error": f"result not JSON-serializable: "
                     f"{type(exc).__name__}: {exc}",
            "error_type": type(exc).__name__,
            "mode": "run_harness_error",
            **({"gpu": result["gpu"]} if _plain_json(result.get("gpu")) else {}),
        }
    for needle in {staging_root, os.path.realpath(staging_root)}:
        if needle:
            text = text.replace(json.dumps(needle)[1:-1], "<staging>")
    return json.loads(text)


# Builds listed by name; the count and seconds cover every build.
_EXT_BUILDS_LISTED = 8


@contextlib.contextmanager
def _counting_ext_builds(target: str = "torch.utils.cpp_extension", cache=None):
    """Record every ``cpp_extension.load``/``load_inline`` call the harness
    makes (build seconds are paid every run in the container). The numbers come
    from posted code's process, so they are statistics, never a verdict. With
    ``cache`` (a ``ChildExtCache``) each call may be answered from a stored
    build and its record says ``cache: hit|miss|skip``."""
    calls: list = []
    saved: dict = {}

    def patch(ext):
        for fn in ("load", "load_inline"):
            orig = getattr(ext, fn, None)
            if callable(orig) and fn not in saved:
                saved[fn] = (ext, orig)
                setattr(ext, fn, _timed_ext_build(orig, fn, calls, cache))

    # Patch on the harness's import, never ours: importing cpp_extension can
    # initialise the driver, and a harness that forks first must find it untouched.
    hook = _PatchOnImport(target, patch)
    if target in sys.modules:
        patch(sys.modules[target])
    else:
        sys.meta_path.insert(0, hook)
    try:
        yield calls
    finally:
        hook.active = False
        if hook in sys.meta_path:
            sys.meta_path.remove(hook)
        for fn, (ext, orig) in saved.items():
            setattr(ext, fn, orig)


class _PatchOnImport:
    """Runs ``patch(module)`` after ``name`` first executes, while active.
    torch's loader is wrapped, never mutated (it may be shared or slotted)."""

    def __init__(self, name: str, patch):
        self.name, self.patch, self.busy, self.active = name, patch, False, True

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.name or self.busy or fullname in sys.modules:
            return None
        import copy
        import importlib.util
        self.busy = True
        try:
            spec = importlib.util.find_spec(fullname)
        except Exception:                   # noqa: BLE001 — torch's own error, raised by the real import
            return None
        finally:
            self.busy = False
        if spec is None or spec.loader is None or \
                not callable(getattr(spec.loader, "exec_module", None)):
            return None
        spec = copy.copy(spec)
        spec.loader = _PatchingLoader(spec.loader, self)
        return spec


class _PatchingLoader:
    """Patches after exec_module unless the hook already exited."""

    def __init__(self, loader, hook):
        self._loader, self._hook = loader, hook

    def create_module(self, spec):
        make = getattr(self._loader, "create_module", None)
        return make(spec) if make is not None else None

    def exec_module(self, module):
        self._loader.exec_module(module)
        if self._hook.active:
            self._hook.patch(module)

    def __getattr__(self, name):            # get_source, is_package, ... as torch's
        return getattr(self._loader, name)


def _timed_ext_build(orig, fn: str, calls: list, cache=None):
    """``orig`` recording each call's start and end; never changes its result."""
    @functools.wraps(orig)
    def timed(*args, **kwargs):
        t = time.monotonic()
        note: dict = {}
        try:
            if cache is None:
                return orig(*args, **kwargs)
            return cache.call(orig, fn, args, kwargs, note)
        finally:
            try:
                name = str(kwargs.get("name", args[0] if args else ""))[:64]
            except Exception:               # noqa: BLE001 — a hostile name
                name = "?"
            calls.append({"fn": fn, "name": name, "start": t, "end": time.monotonic(),
                          **note})
    return timed


def _note_ext_builds(result: dict, timings: dict, calls: list) -> None:
    """Wall seconds with overlapping builds counted once; cache hits excluded."""
    calls = [c for c in calls if c.get("cache") != "hit"]
    if not calls:
        return
    total, reach = 0.0, None
    for c in sorted(calls, key=lambda c: c["start"]):
        lo = c["start"] if reach is None else max(c["start"], reach)
        if c["end"] > lo:
            total += c["end"] - lo
        reach = c["end"] if reach is None else max(reach, c["end"])
    total = round(total, 2)
    timings["ext_build_s"] = total
    listed = [{"fn": c["fn"], "name": c["name"],
               "seconds": round(c["end"] - c["start"], 2)}
              for c in calls[:_EXT_BUILDS_LISTED]]
    result["ext_builds"] = {"count": len(calls), "seconds": total, "calls": listed}


def evaluate_harness_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Stage and evaluate one payload. Never raises: a failure is an
    ``{ok: False, error, error_type}`` result."""
    from ._gpu_verification import _scrubbed_tb_tail

    t0 = time.monotonic()
    timings: dict = {}
    gpu_before = _gpu_before_posted_code()
    raw_payload = payload
    try:
        payload = validate_harness_payload(payload)
    except Exception as exc:  # per-item isolation: reject, never raise
        return {
            "kind": HARNESS_RESULT_KIND,
            "ok": False,
            "passed": None,
            "error": _capped(f"{type(exc).__name__}: {exc}"),
            "error_type": type(exc).__name__,
            "timings": timings,
            "mode": "run_harness_rejected",
            "gpu": gpu_before,
        }

    staging_root = tempfile.mkdtemp(prefix="kbox_harness_")
    old_cwd = os.getcwd()
    # return_files reads through the directory as it is now, before the posted code could rename it
    root_fd = (os.open(staging_root, os.O_RDONLY | os.O_DIRECTORY)
               if payload.get("return_files") else None)
    result: dict
    console = _ConsoleTail()
    ext_calls: list = []        # the extension builds (_counting_ext_builds)
    ext_cache = None            # the build cache, when the router turned it on
    if isinstance(raw_payload, dict) and "_kbox_ext_cache" in raw_payload:
        try:
            from .harness_ext_cache import ChildExtCache
            ext_cache = ChildExtCache.from_payload(raw_payload, staging_root)
        except Exception:                                # noqa: BLE001 — build as before
            ext_cache = None
    verdict: dict = {}
    worker_diag: list = []      # the worker stderr a failure kept
    try:
        try:
            orig_stdout, orig_stderr = sys.stdout, sys.stderr
            sys.stdout = console.stream(orig_stdout)
            sys.stderr = console.stream(orig_stderr)
            try:
                staged_names, staged_hashes = _stage_payload(
                    payload, staging_root)
                os.chdir(staging_root)
                with _counting_ext_builds(cache=ext_cache) as ext_calls:
                    result = _evaluate_staged(staging_root, payload, timings,
                                              staged_names, staged_hashes,
                                              verdict)
            finally:
                sys.stdout, sys.stderr = orig_stdout, orig_stderr
        except Exception as exc:
            from ._cuda_hints import exception_diagnostics
            worker_diag = exception_diagnostics(exc)
            result = {
                "kind": HARNESS_RESULT_KIND,
                "ok": False,
                "passed": verdict.get("passed"),
                "error": _capped(f"{type(exc).__name__}: {exc}"),
                "error_type": type(exc).__name__,
                "traceback": _scrubbed_tb_tail(traceback),
                "timings": timings,
                "mode": "run_harness_error",
            }
            from ._worker_ipc import infra_error_fields
            result.update(infra_error_fields(exc))
        _note_ext_builds(result, timings, ext_calls)
        if ext_cache is not None:
            result["ext_cache"] = ext_cache.stats()
        _stamp_gpu_before(result, gpu_before)
        result.setdefault("security", dict(_SECURITY))
        result["console"] = console.block()
        if payload.get("return_files"):
            # read after the run, failed or not: a capture written before a later error still counts
            try:
                result.update(_return_files(root_fd, payload["return_files"]))
            except Exception as exc:                      # noqa: BLE001 — keep the result and console
                result["files_error"] = _capped(f"{type(exc).__name__}: {exc}")
        if result.get("ok") is not True:
            # PTX the driver cannot JIT
            from ._cuda_hints import add_ptx_jit_hint
            add_ptx_jit_hint(result, result.get("error"), *worker_diag,
                             result["console"].get("text"))
    finally:
        if root_fd is not None:
            try:
                os.close(root_fd)
            except OSError:
                pass  # the posted code ran in this process and may have closed it already
        os.chdir(old_cwd)
        shutil.rmtree(staging_root, ignore_errors=True)
    timings["container_total_s"] = round(time.monotonic() - t0, 4)
    return _scrub_staging_paths(result, staging_root)


def _return_files(root_fd: int, names: list) -> dict:
    """The files the harness left that the payload asked back: ``files`` {name: {data_b64, sha256,
    bytes}}, plus ``files_missing`` and ``files_refused`` {name: why} for the rest. Each name is
    walked from ``root_fd`` (the staging directory, opened before the posted code ran) one part at a
    time, never through a symlink, and only a regular, singly linked file is read, at most
    ``_MAX_RETURN_BYTES`` in all. The posted code runs in this process first, so these checks keep
    honest mistakes out; the router's result cap is the boundary."""
    files: dict = {}
    missing: list = []
    refused: dict = {}
    total = 0
    for name in names:
        opened = []
        try:
            d = root_fd
            parts = name.split("/")
            for part in parts[:-1]:
                d = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=d)
                opened.append(d)
            # no symlink, no blocking on a FIFO; what was opened is what is judged
            fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=d)
        except FileNotFoundError:
            missing.append(name)
            continue
        except OSError:
            refused[name] = "not a regular file in the harness directory"
            continue
        finally:
            for o in opened:
                os.close(o)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            os.close(fd)
            refused[name] = "not a regular file in the harness directory"
            continue
        with os.fdopen(fd, "rb") as fh:
            if total + st.st_size > _MAX_RETURN_BYTES:
                refused[name] = f"past the {_MAX_RETURN_BYTES}-byte total for returned files"
                continue
            try:
                data = fh.read(_MAX_RETURN_BYTES + 1)
            except OSError as exc:
                refused[name] = f"unreadable: {exc.strerror or exc}"
                continue
        if total + len(data) > _MAX_RETURN_BYTES:
            refused[name] = f"past the {_MAX_RETURN_BYTES}-byte total for returned files"
            continue
        total += len(data)
        files[name] = {"data_b64": base64.b64encode(data).decode("ascii"),
                       "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    return {"files": files, **({"files_missing": missing} if missing else {}),
            **({"files_refused": refused} if refused else {})}


def _failure(error: str, error_type: str, mode: str, gpu) -> dict:
    return {"kind": HARNESS_RESULT_KIND, "ok": False, "passed": None,
            "error": error, "error_type": error_type, "mode": mode, "gpu": gpu}


def evaluate_harness_payload_json(payload_json) -> str:
    if isinstance(payload_json, (str, bytes)) \
            and len(payload_json) > _MAX_HARNESS_PAYLOAD_BYTES:
        return json.dumps(_failure(
            f"harness payload too large: {len(payload_json)} bytes "
            f"(max {_MAX_HARNESS_PAYLOAD_BYTES})", "ValueError",
            "run_harness_rejected", _gpu_before_posted_code()))
    if isinstance(payload_json, dict):
        payload = payload_json
    else:
        try:
            payload = json.loads(payload_json)
        except Exception as exc:
            return _result_str(_failure(
                f"invalid payload JSON: {exc}", type(exc).__name__,
                "run_harness_rejected", _gpu_before_posted_code()))
    return _result_str(evaluate_harness_payload(payload))


def _one_item_json(payload_json) -> str:
    """Also traps BaseException: posted code may raise one with a hostile
    ``__reduce__``, which must not reach Modal's pickle."""
    try:
        return evaluate_harness_payload_json(payload_json)
    except BaseException as exc:                         # noqa: BLE001
        return _result_str(_failure(
            _capped(f"the harness raised {type(exc).__name__} outside the evaluator"),
            type(exc).__name__, "run_harness_error", _gpu_before_posted_code()))


def evaluate_harness_payloads_json(payloads_json: list) -> list:
    """Batch entry, run in the child interpreter only. Over the item cap it
    returns one error per item so the parent's length check holds."""
    n = len(payloads_json)
    if n > _MAX_HARNESS_BATCH_ITEMS:
        one = _result_str(_failure(
            f"harness batch too long: {n} items (max {_MAX_HARNESS_BATCH_ITEMS})",
            "ValueError", "run_harness_rejected", _gpu_before_posted_code()))
        return [one for _ in range(n)]
    return [_one_item_json(p) for p in payloads_json]


# ── out-of-process boundary (docs/HARNESS_SECURITY.md) ───────────────────
# Posted code can rebind anything in its own process, even Modal's serializer,
# so the container method never runs it: a fresh child interpreter does, and
# the parent re-parses the child's result file with its own json.

_HARNESS_ENV_STRIP_PREFIXES = (
    "MODAL_",
    "AWS_",
    "OPENAI_",
    "ANTHROPIC_",
    "KBOX_MCP_",
    "KBOX_AUTH_",
    "KBOX_ADMIN_",
)
_HARNESS_ENV_STRIP_EXACT = frozenset({"HF_TOKEN", "GITHUB_TOKEN"})
_HARNESS_ENV_STRIP_SUBSTRS = ("_SECRET", "_TOKEN", "_KEY", "_PASSWORD")
_PIPE_TAIL_BYTES = 65536
_PR_SET_DUMPABLE = 4
_PR_SET_NO_NEW_PRIVS = 38


def _harness_child_env() -> dict[str, str]:
    """Allowlisted child environment for run_harness with credentials/tokens and RSI_TOOL_ENV_PASS stripped."""
    from rsi_core.proc import TOOL_ENV_ALLOW, TOOL_ENV_NEVER, TOOL_ENV_PREFIXES
    allow = set(TOOL_ENV_ALLOW) | {
        "PYTHONPATH", "VIRTUAL_ENV", "XDG_CACHE_HOME", "NVRTC_DEBUG",
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDAPARSERS_NATIVE",
        "KBOX_IDENTITY_BAKED", "KBOX_NO_NCU", "KG_ORACLE_BUILD",
        "CUDA_EDIT", "CUOBJDUMP", "NVDISASM",
        "CC", "CXX", "CUDAHOSTCXX", "PYTORCH_NVCC", "MAX_JOBS", "SOURCE_DATE_EPOCH",
        "KBOX_TIME_SPLIT", "KBOX_POWER_SAMPLES",
    }
    prefixes = tuple(TOOL_ENV_PREFIXES) + (
        "KBOX_HARNESS_", "KBOX_NVRTC_", "KBOX_CUDA_", "KBOX_WORKERS_",
        "KBOX_WORKER_", "KBOX_DEBUG_", "KBOX_VMM_", "SASS_", "KBOX_SASS_",
        "TORCH_", "TRITON_", "NVIDIA_", "NCCL_", "PYTHON",
    )
    cleaned: dict[str, str] = {}
    for k, v in os.environ.items():
        if not (k in allow or k.startswith(prefixes)):
            continue
        if k.startswith(TOOL_ENV_NEVER) or k in _HARNESS_ENV_STRIP_EXACT:
            continue
        if any(k.startswith(pref) for pref in _HARNESS_ENV_STRIP_PREFIXES):
            continue
        if any(sub in k for sub in _HARNESS_ENV_STRIP_SUBSTRS):
            continue
        cleaned[k] = v
    return cleaned


def _harness_child_identity():
    """Return (pw_uid, pw_gid) when running as root; fail closed if kboxuser is missing/root."""
    if os.geteuid() != 0:
        return None
    user = (os.environ.get("KBOX_NVRTC_CHROOT_USER") or "").strip() or "kboxuser"
    try:
        pw = pwd.getpwnam(user)
    except KeyError as exc:
        raise RuntimeError(f"harness isolation requires non-root user {user!r}") from exc
    if pw.pw_uid == 0 or pw.pw_gid == 0:
        raise RuntimeError(f"harness user {user!r} must have non-zero uid and gid")
    return pw.pw_uid, pw.pw_gid


def _child_run_batch(in_path: str, out_path: str) -> None:
    """Child entrypoint. Exits hard so a posted atexit hook cannot run."""
    with contextlib.suppress(OSError, ValueError):
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Set OOM priority before PR_SET_DUMPABLE=0 makes /proc/self/oom_score_adj root-owned.
    from rsi_core.proc import OOM_SCORE_ADJ
    with contextlib.suppress(OSError):
        with open("/proc/self/oom_score_adj", "w") as fh:
            fh.write(str(OOM_SCORE_ADJ))
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
            libc.prctl.restype = ctypes.c_int
            if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
                _os_exit(3)
            if libc.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
                _os_exit(3)
        except (OSError, AttributeError):
            _os_exit(3)
    try:
        if in_path == "-":
            payloads = json.loads(sys.stdin.buffer.read())
        else:
            with open(in_path, "rb") as fh:
                payloads = json.loads(fh.read())
        results = evaluate_harness_payloads_json(payloads)
        data = _dumps(results)
        if type(data) is not str:                        # a rebound serializer
            data = _dumps([_result_str(r) if type(r) is not str else r
                           for r in results])
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(data if type(data) is str else "[]")
    except BaseException:                                # noqa: BLE001
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write("")                             # empty: parent synthesizes
        except BaseException:                            # noqa: BLE001
            pass
        _os_exit(3)
    _os_exit(0)


def _dead_results(n: int, why: str) -> list:
    """Error results the parent builds for a child that gave no usable output."""
    return [_dumps(_failure(why, "RuntimeError", "run_harness_error",
                            {"uuid": None, "why": "the harness child returned no result"}))
            for _ in range(n if isinstance(n, int) and n > 0 else 1)]


def run_harness_batch_isolated(payloads_json: list, *,
                               timeout_s: "float | None" = None,
                               ext_cache_root: "str | None" = None) -> list:
    """Evaluate a batch in a fresh child and return ``len(payloads_json)``
    plain strings rebuilt here. Never raises. ``ext_cache_root`` runs the
    parent half of the extension build cache (kernelbox.harness_ext_cache)."""
    n = len(payloads_json) if isinstance(payloads_json, list) else 1
    cap = _child_result_cap()
    drop_ids = None
    try:
        drop_ids = _harness_child_identity()
    except BaseException as exc:                         # noqa: BLE001
        return _dead_results(n, f"the harness child could not be run ({type(exc).__name__})")
    # When dropping from root -> kboxuser, parent TMPDIR may be 0700 root-owned; /tmp has +x (1777).
    base_tmp = "/tmp" if (drop_ids is not None and os.path.isdir("/tmp")) else None
    d = None
    proc = None
    pgid = None                                          # the finally reads it
    pid_handle = None
    ext_state = None
    try:
        d = tempfile.mkdtemp(prefix="kbox_harness_io_", dir=base_tmp)
        out_path = os.path.join(d, "results.json")
        work_dir = os.path.join(d, "work") if drop_ids is not None else d
        if drop_ids is not None:
            os.makedirs(work_dir, mode=0o700, exist_ok=True)
            out_fd = os.open(out_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(out_fd)
        child_env = _harness_child_env()
        if ext_cache_root is not None:
            from kernelbox.harness_ext_cache import parent_prepare
            payloads_json, ext_state = parent_prepare(
                payloads_json, ext_cache_root, work_dir, child_env=child_env,
            )
        popen_drop = {}
        if drop_ids is not None:
            uid, gid = drop_ids
            cache_dir = os.path.join(work_dir, ".cache")
            os.makedirs(cache_dir, mode=0o700, exist_ok=True)
            child_env["HOME"] = work_dir
            child_env["XDG_CACHE_HOME"] = cache_dir
            child_env["TMPDIR"] = work_dir
            from kerneltools.include_jail import JAIL_ENV, landlock_abi
            if (landlock_abi() < 1
                    and os.environ.get("MODAL_TASK_ID")
                    and not (os.environ.get(JAIL_ENV) or "").strip()):
                # On Modal containers without Landlock, child is already confined as kboxuser +
                # NO_NEW_PRIVS inside the single-use harness container; Backend B chroot needs euid 0.
                child_env[JAIL_ENV] = "off"
            # Keep parent dir d root-owned 0711 so child cannot rename d under /tmp or replace results.json.
            os.chmod(d, 0o711)
            os.chown(out_path, uid, gid)
            os.chown(work_dir, uid, gid)
            os.chmod(work_dir, 0o700)
            for root_dir, subdirs, filenames in os.walk(work_dir):
                for entry in subdirs + filenames:
                    p = os.path.join(root_dir, entry)
                    if not os.path.islink(p):
                        os.chown(p, uid, gid)
            popen_drop = {"user": uid, "group": gid, "extra_groups": []}
        # Not -I/-E: Modal puts kernelbox on PYTHONPATH. cwd is work_dir,
        # so nothing planted in the caller's cwd shadows the import.
        with tempfile.TemporaryFile() as stdin_file:
            stdin_file.write(_dumps(list(payloads_json)).encode("utf-8"))
            stdin_file.seek(0)
            proc = subprocess.Popen(
                [sys.executable, "-c",
                 "import sys; from kernelbox.harness_eval import _child_run_batch;"
                 " _child_run_batch(sys.argv[1], sys.argv[2])",
                 "-", out_path],
                stdin=stdin_file,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                start_new_session=True,                      # its own process group
                umask=0o077,
                cwd=work_dir, env=child_env, **popen_drop)
        # start_new_session: pgid == pid, pinned via pidfd when supported before wait/sweep.
        pgid = proc.pid if isinstance(proc.pid, int) and proc.pid > 1 else None
        from rsi_core import pidfd as _pidfd
        if isinstance(proc, _POPEN_CLASS) and _pidfd.available() and isinstance(proc.pid, int) and proc.pid > 1:
            with contextlib.suppress(OSError, OverflowError):
                pid_handle = _pidfd.PidFd(proc.pid)
        rc, stderr_bytes = _wait_no_reap_with_stderr(proc, timeout_s)
        err_tail = _format_stderr_tail(stderr_bytes)
        if rc is None:
            return _dead_results(n, f"the harness child exceeded its time budget{err_tail}")
        if rc != 0:
            return _dead_results(n, f"the harness child exited with status {rc}{err_tail}")
        raw = _read_child_file(out_path, cap)
        if raw is None:
            return _dead_results(n, f"the harness child wrote no readable result{err_tail}")
        if len(raw) > cap:
            return _dead_results(n, "the harness child wrote an oversized result")
        # Parse a str: json.loads(bytes) would import a codec module the
        # child could have planted.
        try:
            text = raw.decode("utf-8")
            results = json.loads(text)
        except (UnicodeDecodeError, ValueError):
            return _dead_results(n, f"the harness child wrote no valid result{err_tail}")
        if not isinstance(results, list) or len(results) != n \
                or not all(type(r) is str for r in results):
            return _dead_results(
                n, "the harness child result was not a list of result strings")
        if ext_state is not None:
            from kernelbox.harness_ext_cache import parent_collect
            return parent_collect(results, ext_state)
        return results                                   # plain str from json.loads
    except BaseException as exc:                         # noqa: BLE001
        return _dead_results(n, f"the harness child could not be run "
                                f"({type(exc).__name__})")
    finally:
        # Pin and freeze session via pidfds while leader ownership is verified via waitid(P_PIDFD);
        # numeric killpg runs when pidfd is unavailable, waitid/signal failed on partial kernels, or
        # session sweeping could not pin surviving members.
        pidfd_swept = False
        waitid_unusable = False
        if pid_handle is not None:
            def _leader_unreaped() -> bool:
                nonlocal waitid_unusable
                if getattr(proc, "_kbox_leader_lost", False) or waitid_unusable:
                    return False
                if hasattr(os, "P_PIDFD"):
                    try:
                        os.waitid(os.P_PIDFD, pid_handle.fd,
                                  os.WEXITED | os.WNOWAIT | os.WNOHANG)
                        return True
                    except ChildProcessError:
                        with contextlib.suppress(Exception):
                            proc._kbox_leader_lost = True
                        return False
                    except (OSError, ValueError):
                        pass
                if hasattr(os, "P_PID") and isinstance(proc.pid, int) and proc.pid > 1:
                    try:
                        os.waitid(os.P_PID, proc.pid,
                                  os.WEXITED | os.WNOWAIT | os.WNOHANG)
                        return True
                    except ChildProcessError:
                        with contextlib.suppress(Exception):
                            proc._kbox_leader_lost = True
                        return False
                    except (OSError, ValueError):
                        waitid_unusable = True
                        return False
                waitid_unusable = True
                return False

            if _leader_unreaped():
                sig_ok = True
                try:
                    pid_handle.send_signal(signal.SIGSTOP)
                except OSError as exc:
                    if exc.errno != errno.ESRCH:
                        sig_ok = False
                pins = []
                scan_ok = True
                if pgid is not None:
                    try:
                        for _attempt in range(2):
                            pins = _pidfd.pin_session(pgid, is_alive=_leader_unreaped)
                            if pins:
                                pins = _pidfd.stop_session(pgid, pins, is_alive=_leader_unreaped)
                                break
                            if not _leader_unreaped() or not _pidfd.session_members(pgid):
                                break
                    except OSError:
                        scan_ok = False
                try:
                    pid_handle.send_signal(signal.SIGKILL)
                except OSError as exc:
                    if exc.errno != errno.ESRCH:
                        sig_ok = False
                if pins:
                    try:
                        _pidfd.kill_pinned(pins)
                    except OSError:
                        sig_ok = False
                    except BaseException:
                        _pidfd.unpin(pins)
                        raise
                elif pgid is not None and _leader_unreaped():
                    try:
                        survivors = _pidfd.session_members(pgid)
                    except OSError:
                        survivors = []
                        scan_ok = False
                    if survivors and _leader_unreaped():
                        for member in survivors:
                            pfd = None
                            try:
                                pfd = _pidfd.pin_member(member, pgid)
                            except OSError:
                                scan_ok = False
                            if pfd is not None:
                                try:
                                    try:
                                        pfd.send_signal(signal.SIGKILL)
                                    except OSError as exc:
                                        if exc.errno != errno.ESRCH:
                                            sig_ok = False
                                finally:
                                    pfd.close()
                        try:
                            if _pidfd.session_members(pgid):
                                scan_ok = False
                        except OSError:
                            scan_ok = False
                pidfd_swept = scan_ok and sig_ok
        if pgid is not None and not getattr(proc, "_kbox_leader_lost", False):
            if pid_handle is None or waitid_unusable or (not pidfd_swept and _leader_unreaped()):
                _kill_group(pgid)
        if proc is not None:
            err_stream = getattr(proc, "stderr", None)
            if err_stream is not None:
                with contextlib.suppress(OSError):
                    err_stream.close()
            try:
                proc.wait(timeout=2.0)                   # reap the dead leader
            except Exception:                            # noqa: BLE001
                pass
        if pid_handle is not None:
            with contextlib.suppress(OSError):
                pid_handle.close()
        if d is not None:
            shutil.rmtree(d, ignore_errors=True)


def _format_stderr_tail(raw: bytes) -> str:
    if not raw:
        return ""
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    return f": {text[-500:]}"


def _append_bounded(buf: bytearray, chunk: bytes, limit: int = _PIPE_TAIL_BYTES) -> None:
    if not chunk:
        return
    if len(chunk) >= limit:
        buf[:] = chunk[-limit:]
        return
    excess = len(buf) + len(chunk) - limit
    if excess > 0:
        del buf[:excess]
    buf.extend(chunk)


def _drain_pipes(sel: selectors.BaseSelector, bufs: dict[int, bytearray], wait_s: float) -> bool:
    if not sel.get_map():
        if wait_s > 0:
            time.sleep(wait_s)
        return False
    events = sel.select(timeout=max(0.0, wait_s))
    for key, _ in events:
        fd = key.fileobj.fileno()
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            continue
        except OSError:
            chunk = b""
        if not chunk:
            sel.unregister(key.fileobj)
            continue
        _append_bounded(bufs[key.data], chunk)
    return bool(events)


def _wait_no_reap(proc, timeout_s):
    """Exit code (None on timeout) without reaping while concurrently draining stderr."""
    deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
    sel = selectors.DefaultSelector()
    bufs = {1: bytearray()}
    err_stream = getattr(proc, "stderr", None)
    if err_stream is not None:
        with contextlib.suppress(OSError, ValueError):
            os.set_blocking(err_stream.fileno(), False)
            sel.register(err_stream, selectors.EVENT_READ, data=1)
    exit_status = -1
    timed_out = False
    try:
        while True:
            try:
                info = os.waitid(os.P_PID, proc.pid,
                                 os.WEXITED | os.WNOWAIT | os.WNOHANG)
            except ChildProcessError:
                with contextlib.suppress(Exception):
                    proc._kbox_leader_lost = True
                cached_rc = getattr(proc, "returncode", None)
                exit_status = cached_rc if cached_rc is not None else -1
                break
            except (OSError, OverflowError, ValueError):
                exit_status = -1
                break
            if info is not None:
                exit_status = (info.si_status if info.si_code == os.CLD_EXITED
                               else 128 + int(info.si_status or 0))
                break
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break
            slice_s = 0.02 if deadline is None else min(0.02, max(0.0, deadline - time.monotonic()))
            _drain_pipes(sel, bufs, slice_s)
        # Non-blocking flush of any bytes already buffered when the process exited (up to 4 MiB).
        for _ in range(64):
            if not sel.get_map() or not _drain_pipes(sel, bufs, 0.0):
                break
    finally:
        sel.close()
        with contextlib.suppress(Exception):
            proc._kbox_stderr_tail = bytes(bufs[1])
    return None if timed_out else exit_status


def _wait_no_reap_with_stderr(proc, timeout_s) -> tuple["int | None", bytes]:
    """Wait without reaping and return ``(exit_code_or_None, stderr_tail)``."""
    rc = _wait_no_reap(proc, timeout_s)
    tail = getattr(proc, "_kbox_stderr_tail", b"")
    return rc, tail if isinstance(tail, (bytes, bytearray)) else b""


def _child_result_cap() -> int:
    """The configured result cap plus envelope, at least 64 MiB."""
    try:
        from kerneltools import knobs
        configured = int(knobs.env_int("KBOX_HARNESS_RESULTS_MAX_BYTES", 32 << 20))
    except Exception:                                    # noqa: BLE001
        configured = 32 << 20
    return max(64 << 20, configured + (8 << 20))


def _read_child_file(path: str, cap: int) -> "bytes | None":
    """The result file's bytes, or None unless it is a regular file (a FIFO or
    symlink the child planted is refused)."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        chunks, total = [], 0
        while total <= cap:
            try:
                b = os.read(fd, 1 << 20)
            except BlockingIOError:
                return None                              # not a plain regular read
            if not b:
                break
            chunks.append(b)
            total += len(b)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _kill_group(pgid) -> None:
    """SIGKILL a child's own process group. killpg(1) is kill(-1), every
    process we may signal: a fake pid=1 once killed the box, so only a
    pgid > 1 that is not ours is signalled."""
    if not isinstance(pgid, int) or isinstance(pgid, bool) or pgid <= 1 \
            or pgid == os.getpgrp():
        print(f"kbox harness: _kill_group refused pgid={pgid!r} "
              f"(own group={os.getpgrp()}): not a child's own process group",
              file=sys.stderr)
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        return
