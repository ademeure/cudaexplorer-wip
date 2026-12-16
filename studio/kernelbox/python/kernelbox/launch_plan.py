"""Declarative launch plan resolver.

Converts a JSON launch plan into the steps KernelSession.run_steps() executes. No user Python
runs: only safe_eval arithmetic.

Plan format:
{
  "constants": {"BLOCK": 256},          # optional named constants
  "steps": [
    {
      "kernel": 0,                       # kernel index
      # Use exactly one of:
      "grid": "(n + BLOCK - 1) // BLOCK", # int, tuple, or expression
      # "threads": "n",                  # grid = ceil_div(threads, block)
      "block": "BLOCK",                  # int, tuple, or expression
      "smem": 0,                         # optional shared memory bytes
      "when": "n % 1024 == 0",           # optional safe predicate
      "params": [                        # launch parameters in order
        {"ptr": "input", "idx": 0},
        {"ptr": "output", "idx": 0},
        {"scalar": "uint32", "expr": "n"},
        {"scalar": "float32", "value": 1.0},
      ],
      "clear_outputs": true,             # optional: zero outputs before
                                         #   this step; default true for
                                         #   step 0, false for later steps
      "sync": false,                     # optional, default false
      "cooperative": false,              # optional, default false
      "background": false,               # optional: launch on the worker's
                                         #   second stream, no sync (a noise
                                         #   kernel beside the next step)
      "globals": [                       # optional: module __device__ symbols
        {"name": "gscratch", "zero": true},           # memset whole symbol
        {"name": "gshare", "write": {"input": 0, "nbytes": 256}},  # HtoD
        {"name": "gshare", "read": 256}               # DtoH after the sync
      ],
    }
  ]
}

``globals`` (worker protocol v8) act on the launched kernel's module: ``zero`` and ``write``
before the launch, ``read`` after it (``session.last_global_reads[name]``). A reused module keeps
its ``__device__`` arrays between launches, so a launch that needs fresh module state zeroes them.

``cooperative: true`` launches through cuLaunchKernelEx with CU_LAUNCH_ATTRIBUTE_COOPERATIVE, which
makes ``this_grid().sync()`` a real barrier. The grid must fit on the device at once
(``blocks_per_sm * num_sms``) or the driver answers CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE.
Expression variables: :func:`build_expr_context`.
"""
from __future__ import annotations

import contextvars
import base64
import re

from .safe_eval import SafeEvalError, safe_eval, safe_eval_int
# The worker's limits live in launch_limits (KernelScope reads them there too); plans are
# validated against them here, and callers keep importing them from this module.
from kerneltools.launch_limits import (  # noqa: F401  (re-exported)
    GRID_SYMBOLS, WORKER_MAX_BUFFERS, WORKER_MAX_KERNEL_PARAMS, WORKER_MAX_STEP_PARAMS,
    resolve_gpu_count,
)

# torch/numpy load lazily: the MCP server may run without them.
_np = None
_torch = None


def _get_np():
    global _np
    if _np is None:
        import numpy
        _np = numpy
    return _np


def _get_torch():
    global _torch
    if _torch is None:
        import torch
        _torch = torch
    return _torch


_NUMPY_DTYPE_NAMES = (
    "uint8", "uint16", "uint32", "uint64",
    "int8", "int16", "int32", "int64",
    "float16", "float32", "float64",
)


def _numpy_dtype(name: str):
    np = _get_np()
    dt = getattr(np, name, None)
    if dt is None or name not in _NUMPY_DTYPE_NAMES:
        raise ValueError(
            f"Unknown scalar dtype: {name!r}. "
            f"Valid: {', '.join(repr(d) for d in _NUMPY_DTYPE_NAMES)}.")
    return dt


# Cheap validate-time caps on ``pack`` / ``bytes`` params avoid a RAM spike.
_MAX_PACK_FORMAT_LEN = 256       # pack format specifier chars
_MAX_PACK_SIZE_BYTES = 64 * 1024  # struct-packed result bytes
_MAX_BYTES_B64_LEN = 1024 * 1024  # raw base64 string length cap


class PlanNoMatchingStep(ValueError):
    """Raised when every step predicate is false for the concrete case."""


def validate_plan(plan: dict):
    """Structural check of an unresolved plan, at the MCP edge before any compile or GPU
    allocation; ValueError names the first problem's path (``step[i].params[j]``)."""
    if not isinstance(plan, dict):
        raise ValueError("plan must be a dict")
    resolve_gpu_count(plan)
    steps = plan.get("steps")
    if not isinstance(steps, list) or len(steps) == 0:
        raise ValueError("plan must have a non-empty 'steps' list")
    # Larger than any realistic kernel_mode() output.
    _MAX_STEPS = 256
    if len(steps) > _MAX_STEPS:
        raise ValueError(
            f"plan has too many steps: {len(steps)} "
            f"(max {_MAX_STEPS}). Split into multiple submissions "
            "or reduce the kernel_mode() step count.")
    vars_ = plan.get("vars")
    if vars_ is not None:
        if not isinstance(vars_, dict):
            raise ValueError("plan.vars must be an object")
        if len(vars_) > 128:
            raise ValueError(
                f"plan has too many vars: {len(vars_)} (max 128)")
        for k, v in vars_.items():
            if not isinstance(k, str) or not k:
                raise ValueError(f"plan.vars key must be a non-empty str, got {k!r}")
            if isinstance(v, bool) or not isinstance(v, (int, float, str)):
                raise ValueError(
                    f"plan.vars[{k!r}] must be int, float, or expression str")
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"step[{i}] must be a dict")
        if "kernel" not in step:
            raise ValueError(f"step[{i}] missing 'kernel' index")
        if "when" in step:
            when = step["when"]
            if not isinstance(when, (str, int, float, bool)):
                raise ValueError(
                    f"step[{i}].when must be bool, int, float, or "
                    f"expression str, got {type(when).__name__}")
        # Bool only: it selects a launch ABI, and a truthy coerce turns a typo into a
        # silently non-cooperative launch.
        if "cooperative" in step and not isinstance(
                step["cooperative"], bool):
            raise ValueError(
                f"step[{i}].cooperative must be bool (true/false), got "
                f"{type(step['cooperative']).__name__}="
                f"{step['cooperative']!r}")
        if "background" in step and not isinstance(step["background"], bool):
            raise ValueError(
                f"step[{i}].background must be bool (true/false), got "
                f"{type(step['background']).__name__}")
        if "globals" in step:
            _validate_step_globals(step["globals"], f"step[{i}]")
        step_vars = step.get("vars")
        if step_vars is not None:
            if not isinstance(step_vars, dict):
                raise ValueError(f"step[{i}].vars must be an object")
            if len(step_vars) > 64:
                raise ValueError(
                    f"step[{i}] has too many vars: {len(step_vars)} "
                    "(max 64)")
            for k, v in step_vars.items():
                if not isinstance(k, str) or not k:
                    raise ValueError(
                        f"step[{i}].vars key must be a non-empty str, "
                        f"got {k!r}")
                if isinstance(v, bool) or not isinstance(v, (int, float, str)):
                    raise ValueError(
                        f"step[{i}].vars[{k!r}] must be int, float, "
                        "or expression str")
        kernel_idx = step["kernel"]
        if (not isinstance(kernel_idx, int)
                or isinstance(kernel_idx, bool)
                or kernel_idx < 0):
            raise ValueError(
                f"step[{i}].kernel must be a non-negative int, "
                f"got {kernel_idx!r}")
        if "params" not in step:
            raise ValueError(f"step[{i}] missing 'params' list")
        has_grid = "grid" in step
        has_threads = "threads" in step
        if has_grid and has_threads:
            raise ValueError(
                f"step[{i}] must specify either 'grid' or 'threads', "
                "not both")
        if has_threads and "block" not in step:
            raise ValueError(
                f"step[{i}].threads requires step[{i}].block so grid "
                "can be derived as ceil_div(threads, block)")
        # Same cap as _ser_step, so both paths fail at the same count.
        if len(step["params"]) > WORKER_MAX_STEP_PARAMS:
            raise ValueError(
                f"step[{i}] has too many params: "
                f"{len(step['params'])} (max {WORKER_MAX_STEP_PARAMS}). "
                "Pack related scalars into a struct or move bulk data "
                "to a pointer.")
        # A TMA descriptor forces the kernelParams path, whose C arg array holds 64
        # (WORKER_MAX_KERNEL_PARAMS); the worker used to drop params past it silently.
        if (len(step["params"]) > WORKER_MAX_KERNEL_PARAMS
                and any(isinstance(p, dict) and "tma_desc" in p
                        for p in step["params"])):
            raise ValueError(
                f"step[{i}] has {len(step['params'])} params with a "
                "tma_desc present: TMA descriptors require the "
                "kernelParams launch path, which supports at most 64 "
                "params (WORKER_MAX_KERNEL_PARAMS). Pack related "
                "scalars into a struct or move bulk data to a pointer.")
        # A cooperative launch has no extra[] buffer either: the same 64 cap.
        if (len(step["params"]) > WORKER_MAX_KERNEL_PARAMS
                and step.get("cooperative")):
            raise ValueError(
                f"step[{i}] has {len(step['params'])} params with "
                "cooperative=true: cooperative launches use the "
                "kernelParams path, which supports at most 64 params "
                "(WORKER_MAX_KERNEL_PARAMS).")
        if step.get("cooperative"):
            refuse_cooperative_param_bytes(step["params"], label=f"step[{i}].params")
        for j, param in enumerate(step["params"]):
            if not isinstance(param, dict):
                raise ValueError(f"step[{i}].params[{j}] must be a dict")
            # Every key resolve_param handles, or valid pack/bytes/tma_desc
            # params get a misleading error.
            if not (param.keys() & {"ptr", "scalar", "pack",
                                     "bytes", "tma_desc", "gpu_id", "num_gpu"}):
                raise ValueError(
                    f"step[{i}].params[{j}] must have one of "
                    "'ptr', 'scalar', 'pack', 'bytes', 'tma_desc' "
                    f"(got keys: {sorted(param)}). Examples: "
                    "{'ptr': 'input|output|scratch', 'idx': N, "
                    "'offset': N?} / {'scalar': 'uint32|float32|"
                    "...|bool', 'value': V} / {'pack': "
                    "'<struct-fmt>', 'value': V} / {'bytes': "
                    "'<base64>'} / {'tma_desc': {...}}")
            for key in ("gpu_id", "num_gpu"):
                if key in param and param[key] not in ("int32", "uint32", "int64", "uint64"):
                    raise ValueError(f"step[{i}].params[{j}].{key} must name an integer dtype")
            if param.keys() & {"gpu_id", "num_gpu"} and len(param) != 1:
                raise ValueError(f"step[{i}].params[{j}]: a GPU constant must be the only parameter key")
            if "ptr" in param and "index" in param:
                raise ValueError(
                    f"step[{i}].params[{j}].ptr uses deprecated "
                    "'index'; use 'idx'")
            if "pack" in param:
                fmt = param["pack"]
                if not isinstance(fmt, str):
                    raise ValueError(
                        f"step[{i}].params[{j}].pack must be a str "
                        f"struct-format, got {type(fmt).__name__}")
                if len(fmt) > _MAX_PACK_FORMAT_LEN:
                    raise ValueError(
                        f"step[{i}].params[{j}].pack format "
                        f"{len(fmt)} chars exceeds cap "
                        f"{_MAX_PACK_FORMAT_LEN}")
                import struct as _struct
                try:
                    predicted = _struct.calcsize(fmt)
                except _struct.error as exc:
                    raise ValueError(
                        f"step[{i}].params[{j}].pack invalid "
                        f"format {fmt!r}: {exc}") from exc
                if predicted > _MAX_PACK_SIZE_BYTES:
                    raise ValueError(
                        f"step[{i}].params[{j}].pack would produce "
                        f"{predicted} bytes (max "
                        f"{_MAX_PACK_SIZE_BYTES})")
            # Kind and index are checked here; the session-bound range stays in
            # resolve_param. Before, an unknown kind silently targeted the output arena
            # and a negative index wrapped.
            if "tma_desc" in param:
                desc = param["tma_desc"]
                if not isinstance(desc, dict):
                    raise ValueError(
                        f"step[{i}].params[{j}].tma_desc must be a "
                        f"dict, got {type(desc).__name__}")
                if "kind" in desc and desc["kind"] not in (
                        "input", "output", "scratch"):
                    raise ValueError(
                        f"step[{i}].params[{j}].tma_desc kind "
                        f"{desc['kind']!r} invalid. Valid (lowercase, "
                        "case-sensitive): 'input', 'output', 'scratch'.")
                if "index" in desc:
                    t_idx = desc["index"]
                    if (isinstance(t_idx, bool)
                            or not isinstance(t_idx, int) or t_idx < 0):
                        raise ValueError(
                            f"step[{i}].params[{j}].tma_desc index must "
                            f"be a non-negative int, got {t_idx!r}")
                # ``offset`` needs capability run_cubin_tma_offset (a worker without it encodes at
                # the base); the client gates on it, and the value is checked here.
                if "offset" in desc:
                    from ._tma_geometry import check_tma_offset
                    check_tma_offset(
                        desc["offset"], desc.get("interleave", 0) or 0,
                        what=f"step[{i}].params[{j}].tma_desc")
            if "bytes" in param:
                b = param["bytes"]
                if not isinstance(b, str):
                    raise ValueError(
                        f"step[{i}].params[{j}].bytes must be a str "
                        f"(base64), got {type(b).__name__}")
                if len(b) > _MAX_BYTES_B64_LEN:
                    raise ValueError(
                        f"step[{i}].params[{j}].bytes base64 length "
                        f"{len(b)} exceeds cap {_MAX_BYTES_B64_LEN}")
            # The dtype must be in the numpy allowlist (or "bool"), and a bool value a bool or int.
            if "scalar" in param:
                dtype = param["scalar"]
                if not isinstance(dtype, str):
                    raise ValueError(
                        f"step[{i}].params[{j}].scalar dtype must "
                        f"be a str, got {type(dtype).__name__}")
                _allowed = set(_NUMPY_DTYPE_NAMES) | {"bool"}
                if dtype not in _allowed:
                    raise ValueError(
                        f"step[{i}].params[{j}].scalar dtype "
                        f"{dtype!r} not in allowlist: "
                        f"{sorted(_allowed)}")
                if dtype == "bool" and "value" in param:
                    v = param["value"]
                    if not isinstance(v, (bool, int)):
                        raise ValueError(
                            f"step[{i}].params[{j}].scalar bool "
                            f"value must be bool or int, got "
                            f"{type(v).__name__}={v!r}")
                if ("value" not in param and
                        "expr" not in param):
                    raise ValueError(
                        f"step[{i}].params[{j}].scalar needs "
                        f"'value' or 'expr'")


_NUM_SMS_CACHE: dict[int, int] = {}

# The SM count of this request's worker when it is not the device's: an ``exec_side`` worker runs
# on one locality domain's SMs (about 70 of a B200's 148). Request-scoped.
_NUM_SMS_OVERRIDE = contextvars.ContextVar("kbox_num_sms_override",
                                           default=None)


def override_num_sms(num_sms):
    """Bind ``num_sms`` for this request's plan expressions; returns a restore callable."""
    if num_sms is None:
        return lambda: None
    token = _NUM_SMS_OVERRIDE.set(int(num_sms))
    return lambda: _NUM_SMS_OVERRIDE.reset(token)


def _device_num_sms():
    """SM count of this process's CUDA device (plans resolve on the GPU host), cached
    per device; None without a device, so a plan naming ``num_sms`` fails loudly
    instead of launching nothing."""
    override = _NUM_SMS_OVERRIDE.get()
    if override is not None:
        return override
    try:
        torch = _get_torch()
        if not torch.cuda.is_available():
            return None
        index = int(torch.cuda.current_device())
        cached = _NUM_SMS_CACHE.get(index)
        if cached is None:
            cached = int(torch.cuda.get_device_properties(
                index).multi_processor_count)
            _NUM_SMS_CACHE[index] = cached
        return cached
    except Exception:
        # Driver trouble is "no opinion": every other context variable still resolves.
        return None


def build_expr_context(inputs: list,
                       constants: dict | None = None,
                       extra_context: dict | None = None,
                       variables: dict | None = None) -> dict[str, int | float | tuple]:
    """The name -> int/float context ``safe_eval`` evaluates plan expressions in: ``n``,
    ``ndim``, ``rows``, ``cols``, ``depth``, ``elements[i]``, ``shapes[i][d]``, ``num_sms``
    (omitted without a CUDA device), then ``constants``, trusted ``extra_context`` and
    ``variables``. Raises ValueError "must be int or float" for any other value."""
    ctx: dict[str, int | float | tuple] = {}
    if inputs:
        t0 = inputs[0]
        ctx["n"] = int(t0.numel())
        ctx["ndim"] = int(t0.ndim)
        if t0.ndim >= 1:
            ctx["rows"] = int(t0.shape[0])
        else:
            ctx["rows"] = 1
        if t0.ndim >= 2:
            ctx["cols"] = int(t0.shape[1])
        else:
            ctx["cols"] = 1
        if t0.ndim >= 3:
            ctx["depth"] = int(t0.shape[2])
        shapes = []
        elements = []
        for t in inputs:
            numel = int(t.numel())
            shapes.append(tuple(int(dim) for dim in t.shape))
            elements.append(numel)
        ctx["shapes"] = tuple(shapes)
        ctx["elements"] = tuple(elements)
    num_sms = _device_num_sms()
    if num_sms is not None:
        ctx["num_sms"] = num_sms
    if constants:
        # Typical plans have 5-10; more is a silent performance cliff.
        _MAX_CONSTANTS = 64
        if len(constants) > _MAX_CONSTANTS:
            raise ValueError(
                f"plan has too many constants: {len(constants)} "
                f"(max {_MAX_CONSTANTS}). Inline them into "
                "expressions or consolidate.")
        _merge_numeric_context(ctx, constants, label="Constant")
    if extra_context:
        _MAX_EXTRA_CONTEXT = 256
        if len(extra_context) > _MAX_EXTRA_CONTEXT:
            raise ValueError(
                f"task launch_context has too many entries: "
                f"{len(extra_context)} (max {_MAX_EXTRA_CONTEXT})")
        _merge_numeric_context(ctx, extra_context, label="launch_context")
    if variables:
        _MAX_VARIABLES = 128
        if len(variables) > _MAX_VARIABLES:
            raise ValueError(
                f"plan has too many vars: {len(variables)} "
                f"(max {_MAX_VARIABLES})")
        for k, expr in variables.items():
            if isinstance(expr, bool):
                raise ValueError(
                    f"Variable '{k}' is a bool — use int 0/1 explicitly "
                    "if that's what you meant.")
            if isinstance(expr, (int, float)):
                value = expr
            elif isinstance(expr, str):
                value = safe_eval(expr, ctx)
                if isinstance(value, tuple):
                    raise ValueError(
                        f"Variable '{k}' must resolve to int or float, "
                        f"got tuple from {expr!r}")
            else:
                raise ValueError(
                    f"Variable '{k}' must be int, float, or expression str, "
                    f"got {type(expr).__name__}")
            _merge_numeric_context(ctx, {k: value}, label="Variable")
    return ctx


def _merge_numeric_context(ctx: dict[str, int | float], values: dict,
                           *, label: str) -> None:
    for k, v in values.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"{label} key must be a non-empty str, got {k!r}")
        # isinstance(True, int) holds.
        if isinstance(v, bool):
            raise ValueError(
                f"{label} '{k}' is a bool — use int 0/1 explicitly "
                "if that's what you meant.")
        if not isinstance(v, (int, float)):
            raise ValueError(
                f"{label} '{k}' must be int or float, got {type(v).__name__}")
        if k in ctx and ctx[k] != v:
            raise ValueError(
                f"{label} '{k}' collides with existing expression "
                f"context value {ctx[k]!r} (got {v!r})")
        ctx[k] = v


# kbox_protocol.h WORKER_MAX_GLOBAL*; _worker_proto imports them and a test pins them to the header.
WORKER_MAX_GLOBALS = 16
WORKER_MAX_GLOBAL_NAME = 128
WORKER_MAX_GLOBAL_BYTES = 16 << 20
_GLOBAL_NAME_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_$]{0,%d}$" % (WORKER_MAX_GLOBAL_NAME - 1))
_MAX_STEP_GLOBALS = WORKER_MAX_GLOBALS
_MAX_GLOBAL_BYTES = WORKER_MAX_GLOBAL_BYTES


def _validate_step_globals(gl, where: str) -> None:
    if not isinstance(gl, list):
        raise ValueError(f"{where}.globals must be a list")
    if len(gl) > _MAX_STEP_GLOBALS:
        raise ValueError(f"{where}.globals: at most {_MAX_STEP_GLOBALS} entries")
    for j, g in enumerate(gl):
        lbl = f"{where}.globals[{j}]"
        if not isinstance(g, dict):
            raise ValueError(f"{lbl} must be a dict")
        name = g.get("name")
        if not isinstance(name, str) or not _GLOBAL_NAME_RE.match(name):
            raise ValueError(f"{lbl}.name must be a __device__ symbol name (got {name!r})")
        ops = [k for k in ("zero", "write", "read") if k in g]
        if len(ops) != 1:
            raise ValueError(f"{lbl} needs exactly one of zero / write / read")
        op = ops[0]
        if op == "zero" and g["zero"] is not True:
            raise ValueError(f"{lbl}.zero must be true")
        if op == "read":
            n = g["read"]
            if isinstance(n, bool) or not isinstance(n, int) or not (1 <= n <= _MAX_GLOBAL_BYTES):
                raise ValueError(f"{lbl}.read must be an int in 1..{_MAX_GLOBAL_BYTES}")
        if op == "write":
            w = g["write"]
            if not isinstance(w, dict):
                raise ValueError(f"{lbl}.write must be a dict")
            if "input" in w:
                idx, n = w.get("input"), w.get("nbytes")
                if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                    raise ValueError(f"{lbl}.write.input must be a non-negative int")
                if isinstance(n, bool) or not isinstance(n, int) or not (1 <= n <= _MAX_GLOBAL_BYTES):
                    raise ValueError(f"{lbl}.write.nbytes must be an int in 1..{_MAX_GLOBAL_BYTES}")
            elif "data_b64" in w:
                if not isinstance(w["data_b64"], str) or not w["data_b64"]:
                    raise ValueError(f"{lbl}.write.data_b64 must be a non-empty base64 string")
                if len(w["data_b64"]) > _MAX_GLOBAL_BYTES * 2:
                    raise ValueError(f"{lbl}.write.data_b64 is too large")
            else:
                raise ValueError(f"{lbl}.write needs 'input' + 'nbytes' or 'data_b64'")


def _resolve_globals(gl: list, input_tensors) -> list:
    """Step ``globals`` -> the worker form ``{"name", "op", "nbytes", "data"}``; a write from an
    input takes its bytes now, so the worker receives literal bytes."""
    out = []
    for g in gl:
        name = g["name"]
        if "zero" in g:
            out.append({"name": name, "op": "zero", "nbytes": 0})
        elif "read" in g:
            out.append({"name": name, "op": "read", "nbytes": int(g["read"])})
        else:
            w = g["write"]
            if "data_b64" in w:
                data = base64.b64decode(w["data_b64"], validate=True)
            else:
                idx, n = int(w["input"]), int(w["nbytes"])
                if input_tensors is None or idx >= len(input_tensors):
                    raise ValueError(f"globals write from input {idx}: no such input")
                torch = _get_torch()
                t = input_tensors[idx]
                raw = t.detach().reshape(-1).contiguous().view(torch.uint8)
                if raw.numel() < n:
                    raise ValueError(
                        f"globals write of {n} bytes from input {idx}: it has "
                        f"only {raw.numel()} bytes")
                data = raw[:n].cpu().numpy().tobytes()
            out.append({"name": name, "op": "write", "nbytes": len(data), "data": data})
    return out


def enabled_step_specs(plan: dict, input_tensors: list, n: int | None = None,
                       extra_context: dict | None = None) -> list[dict]:
    """The step specs ``resolve_plan`` would launch, unresolved: each ``when`` evaluated over
    the same context, with no session or GPU (one_off_run's repeat checks ask this)."""
    validate_plan(plan)
    ctx = build_expr_context(
        input_tensors, plan.get("constants", {}), extra_context, plan.get("vars"))
    if n is not None:
        ctx["n"] = n
    out = []
    for i, step_spec in enumerate(plan["steps"]):
        try:
            if _step_enabled(step_spec, _ctx_with_step_vars(step_spec, ctx)):
                out.append(step_spec)
        except (SafeEvalError, ValueError, KeyError, IndexError,
                TypeError) as exc:
            raise ValueError(f"Error resolving step[{i}]: {exc}") from exc
    return out


def resolve_plan(plan: dict, session, input_tensors: list,
                 out_specs=None, n: int | None = None,
                 extra_context: dict | None = None) -> list[dict]:
    """Resolve a plan into the concrete launch steps session.run_steps() takes."""
    validate_plan(plan)
    constants = plan.get("constants", {})
    ctx = build_expr_context(
        input_tensors, constants, extra_context, plan.get("vars"))
    if n is not None:
        ctx["n"] = n

    buffer_bytes = _buffer_bytes(input_tensors, out_specs, session)
    steps = []
    for i, step_spec in enumerate(plan["steps"]):
        try:
            step_ctx = _ctx_with_step_vars(step_spec, ctx)
            if not _step_enabled(step_spec, step_ctx):
                continue
            step = _resolve_step(step_spec, step_ctx, session,
                                 input_tensors=input_tensors,
                                 buffer_bytes=buffer_bytes)
            steps.append(step)
        except (SafeEvalError, ValueError, KeyError, IndexError,
                TypeError) as exc:
            # a subscript into a new table), the wrapper catches it too.
            raise ValueError(f"Error resolving step[{i}]: {exc}") from exc
    if not steps:
        raise PlanNoMatchingStep(
            "Plan resolved to zero launch steps; check step.when predicates")
    return steps


def _buffer_bytes(input_tensors, out_specs, session=None) -> dict:
    """Each buffer's size by kind, bounding a tensor map at an offset;
    unreadable is None (skipped)."""
    def _in(t):
        try:
            return int(t.numel()) * int(t.element_size())
        except Exception:
            return None

    def _out(spec):
        try:
            dt, count = spec
            torch = _get_torch()
            if not isinstance(dt, torch.dtype):
                dt = getattr(torch, str(dt).replace("torch.", ""))
            return int(count) * torch.empty(0, dtype=dt).element_size()
        except Exception:
            return None
    mib = getattr(session, "_persistent_scratch_mib", None)
    scratch = (int(mib) << 20 if isinstance(mib, int)
               and not isinstance(mib, bool) and mib > 0 else None)
    return {"input": [_in(t) for t in (input_tensors or [])],
            "output": [_out(s) for s in (out_specs or [])],
            "scratch": [scratch]}


def _ctx_with_step_vars(spec: dict, ctx: dict) -> dict:
    variables = spec.get("vars")
    if not variables:
        return ctx
    out = dict(ctx)
    for k, expr in variables.items():
        if isinstance(expr, bool):
            raise ValueError(
                f"Step variable '{k}' is a bool — use int 0/1 explicitly "
                "if that's what you meant.")
        if isinstance(expr, (int, float)):
            value = expr
        elif isinstance(expr, str):
            value = safe_eval(expr, out)
            if isinstance(value, tuple):
                raise ValueError(
                    f"Step variable '{k}' must resolve to int or float, "
                    f"got tuple from {expr!r}")
        else:
            raise ValueError(
                f"Step variable '{k}' must be int, float, or expression str, "
                f"got {type(expr).__name__}")
        _merge_numeric_context(out, {k: value}, label="Step variable")
    return out


def _step_enabled(spec: dict, ctx: dict) -> bool:
    """``when`` is just another safe expression over the context: it can only choose
    whether this step launches."""
    if "when" not in spec:
        return True
    pred = spec["when"]
    if isinstance(pred, bool):
        return pred
    if isinstance(pred, (int, float)):
        return bool(pred)
    value = safe_eval(str(pred), ctx)
    if isinstance(value, tuple):
        raise ValueError(f"when predicate must resolve to scalar, got {value!r}")
    return bool(value)


def _resolve_step(spec: dict, ctx: dict, session, input_tensors=None,
                  buffer_bytes: dict | None = None) -> dict:
    kernel_idx = spec["kernel"]
    # Same wording as validate_plan, which normally runs first.
    if not isinstance(kernel_idx, int) or kernel_idx < 0:
        raise ValueError(
            f"step['kernel'] must be a non-negative int, "
            f"got {kernel_idx!r}")
    if kernel_idx >= len(session._entries):
        raise ValueError(
            f"kernel index {kernel_idx} out of range "
            f"(have {len(session._entries)} kernels)")

    step: dict = {
        "kernel": session.kernels[kernel_idx],
    }

    block = spec.get("block")
    if block is not None:
        step["block"] = _resolve_dim(block, ctx, "block")

    # Grid, or derived grid from total logical threads.
    grid = spec.get("grid")
    threads = spec.get("threads")
    if grid is not None:
        step["grid"] = _resolve_dim(grid, ctx, "grid")
    elif threads is not None:
        if "block" not in step:
            raise ValueError("threads requires block")
        step["grid"] = _grid_from_threads(
            _resolve_dim(threads, ctx, "threads"), step["block"])

    smem = spec.get("smem")
    if smem is not None:
        step["smem"] = safe_eval_int(smem, ctx)

    if "clear_outputs" in spec:
        step["clear_outputs"] = bool(spec["clear_outputs"])
    if "sync" in spec:
        step["sync"] = bool(spec["sync"])
    if "cooperative" in spec:
        step["cooperative"] = bool(spec["cooperative"])
    if "n" in spec:
        step["n"] = safe_eval_int(spec["n"], ctx)
    if spec.get("background"):
        step["background"] = True
    if spec.get("globals"):
        step["globals"] = _resolve_globals(spec["globals"], input_tensors)

    step["params"] = [
        resolve_param(p, ctx, session, buffer_bytes=buffer_bytes)
        for p in spec["params"]
    ]

    return step


def _resolve_dim(value, ctx, label):
    """A grid or block dimension (int, tuple or expression), whole and within CUDA's u32 cap, so
    an overflow fails here with the field's name instead of at launch."""
    if isinstance(value, int) and not isinstance(value, bool):
        _check_dim_range(value, label, value)
        return value
    if isinstance(value, (list, tuple)):
        if len(value) > 3:
            raise ValueError(
                f"{label} has {len(value)} dimensions; CUDA launches "
                "support at most 3")
        out = tuple(safe_eval_int(v, ctx) for v in value)
        for i, v in enumerate(out):
            _check_dim_range(v, f"{label}[{i}]", value)
        return out
    result = safe_eval(str(value), ctx)
    if isinstance(result, tuple):
        out = []
        for v in result:
            if isinstance(v, float) and not v.is_integer():
                raise ValueError(
                    f"grid/block tuple element {v!r} is fractional — "
                    f"dims must be whole numbers (expr: {value!r}).")
            iv = int(v)
            _check_dim_range(iv, label, value)
            out.append(iv)
        return tuple(out)
    if isinstance(result, float) and not result.is_integer():
        raise ValueError(
            f"grid/block expression {value!r} → {result!r} (fractional) "
            "— dims must be whole numbers.")
    iv = int(result)
    _check_dim_range(iv, label, value)
    return iv


def _grid_from_threads(threads, block):
    thread_dims = _dim_tuple(threads)
    block_dims = _dim_tuple(block)
    dims = max(len(thread_dims), len(block_dims))
    if dims > 3:
        raise ValueError(
            f"threads/block dimensionality {dims} exceeds CUDA's 3D "
            "launch limit")
    thread_dims = thread_dims + (1,) * (dims - len(thread_dims))
    block_dims = block_dims + (1,) * (dims - len(block_dims))
    grid = []
    for i, (t, b) in enumerate(zip(thread_dims, block_dims)):
        if b <= 0:
            raise ValueError(
                f"block[{i}] must be positive when deriving grid "
                f"from threads, got {b}")
        value = (t + b - 1) // b
        _check_dim_range(value, f"grid[{i}]", f"threads={threads!r}, block={block!r}")
        grid.append(value)
    return grid[0] if len(grid) == 1 else tuple(grid)


def _dim_tuple(value) -> tuple[int, ...]:
    if isinstance(value, tuple):
        return value
    return (value,)


_MAX_DIM = (1 << 31) - 1


def _check_dim_range(v, label, orig):
    if not isinstance(v, int) or isinstance(v, bool):
        raise ValueError(
            f"{label} dim must resolve to int, got "
            f"{type(v).__name__}={v!r} (from {orig!r})")
    if v == 0:
        raise ValueError(
            f"{label} dim=0 is not launchable (from {orig!r}); CUDA grid "
            "and block dims are >= 1")
    if not (1 <= v <= _MAX_DIM):
        raise ValueError(
            f"{label} dim={v} out of CUDA range "
            f"[1, {_MAX_DIM}] (from {orig!r}). Grid/block y/z "
            "limits are lower (65535 / 1024) — tighten further "
            "if your target arch requires.")


def resolve_param(param: dict, ctx: dict, session,
                   buffer_bytes: dict | None = None) -> object:
    """One step parameter: ``ptr``, ``scalar`` (``value`` or ``expr``),
    ``tma_desc``, ``pack`` or ``bytes``."""
    if "ptr" in param:
        kind = param["ptr"]   # "input", "output", "scratch"
        if "index" in param:
            raise ValueError("ptr param uses deprecated 'index'; use 'idx'")
        idx = param.get("idx", 0)
        offset = param.get("offset", 0)
        if isinstance(offset, str):
            offset = safe_eval_int(offset, ctx)
        # A negative offset would point before the buffer; refuse it at the Python edge.
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise ValueError(
                f"ptr param 'offset' must be an int (got {type(offset).__name__})")
        if offset < 0:
            raise ValueError(
                f"ptr param 'offset' must be non-negative, got {offset}")

        # Check the index before indexing: a negative one wrapped to the last buffer.
        if kind in ("input", "output"):
            if (not isinstance(idx, int)
                    or isinstance(idx, bool) or idx < 0):
                raise ValueError(
                    f"ptr param 'idx' must be a non-negative int, "
                    f"got {idx!r}")
            tbl = (session.input_ptrs if kind == "input"
                   else session.output_ptrs)
            count = len(tbl)
            if idx >= count:
                # submit_plan defaults to one output, so name the knob when idx 1+ fails.
                hint = ""
                if kind == "output":
                    hint = (f" — pass outputs=[...] with at least "
                            f"{idx + 1} entries (e.g. "
                            f"\"bfloat16;n=<elements>\" each); it "
                            f"defaults to 1")
                raise ValueError(
                    f"{kind} ptr idx {idx} out of range "
                    f"({count} {kind}s available){hint}")

        if kind == "input":
            return session.input_ptrs[idx] + offset
        elif kind == "output":
            return session.output_ptrs[idx] + offset
        elif kind == "scratch":
            return session.scratch_ptr + offset
        else:
            raise ValueError(
                f"Unknown ptr kind: {kind!r}. "
                "Valid (lowercase, case-sensitive): "
                "'input', 'output', 'scratch'.")

    if "gpu_id" in param:
        from .param_packing import GpuId
        return GpuId(param["gpu_id"])
    if "num_gpu" in param:
        from .param_packing import NumGpu
        return NumGpu(param["num_gpu"])
    if "scalar" in param:
        dtype_name = param["scalar"]
        # ``value`` before ``expr``, as for numeric scalars; the bool path once ignored ``expr``.
        if dtype_name == "bool":
            if "value" in param:
                return bool(param["value"])
            if "expr" in param:
                return bool(safe_eval(str(param["expr"]), ctx))
            return False
        np_dtype = _numpy_dtype(dtype_name)
        if "value" in param:
            value = param["value"]
        elif "expr" in param:
            value = safe_eval(str(param["expr"]), ctx)
        else:
            raise ValueError("scalar param needs 'value' or 'expr'")
        return np_dtype(value)

    if "tma_desc" in param:
        from ._spec_parse import _resolve_dtype
        from ._tma import _TMADescBuilder
        desc = param["tma_desc"]
        required = ("kind", "index", "dtype", "shape", "box_shape")
        missing = [k for k in required if k not in desc]
        if missing:
            raise ValueError(
                f"tma_desc param missing required fields: {missing}. "
                f"Required: {list(required)}; optional: 'strides', "
                "'elem_strides', 'swizzle', 'l2_promo', 'oob_fill', "
                "'interleave'.")
        # As for ptr: an unknown kind resolved to the output arena and a negative index wrapped,
        # encoding the CUtensorMap on the wrong buffer.
        kind = desc["kind"]
        if kind not in ("input", "output", "scratch"):
            raise ValueError(
                f"Unknown tma_desc kind: {kind!r}. "
                "Valid (lowercase, case-sensitive): "
                "'input', 'output', 'scratch'.")
        idx = desc["index"]
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise ValueError(
                f"tma_desc 'index' must be a non-negative int, "
                f"got {idx!r}")
        if kind in ("input", "output"):
            tbl = (session.input_ptrs if kind == "input"
                   else session.output_ptrs)
            count = len(tbl)
            if idx >= count:
                raise ValueError(
                    f"tma_desc {kind} index {idx} out of range "
                    f"({count} {kind}s available)")
        dtype = _resolve_dtype(desc["dtype"])
        builder = _TMADescBuilder(
            kind=desc["kind"],
            index=desc["index"],
            dtype=dtype,
            shape=desc["shape"],
            box_shape=desc["box_shape"],
            strides=desc.get("strides"),
            elem_strides=desc.get("elem_strides"),
            swizzle=desc.get("swizzle", 0),
            l2_promo=desc.get("l2_promo", 0),
            oob_fill=desc.get("oob_fill", 0),
            interleave=desc.get("interleave", 0),
            offset=desc.get("offset", 0),
        )
        if "offset" in desc:
            # A map at an offset shares its buffer and must stay inside it; one at the base keeps
            # its unbounded meaning. Scratch is one region, so its index means nothing.
            size = ((buffer_bytes or {}).get(kind) or [])
            at = 0 if kind == "scratch" else idx
            size = size[at] if at < len(size) else None
            if size is not None:
                from ._tma_geometry import tma_reach_bytes
                reach = tma_reach_bytes(
                    dtype.itemsize, desc["shape"], desc.get("strides"))
                if builder.offset + reach > size:
                    raise ValueError(
                        f"tma_desc {kind} index {idx}: offset "
                        f"{builder.offset} + reach {reach} bytes = "
                        f"{builder.offset + reach} runs past the buffer's "
                        f"{size} bytes (reach = element bytes x shape[0] "
                        "+ sum((shape[i] - 1) x strides[i - 1]))")
        return builder

    if "pack" in param:
        if "value" not in param:
            raise ValueError(
                "pack param requires a 'value' field. Shape: "
                "{'pack': '<struct format>', 'value': <python value>}. "
                f"Got: {sorted(param)}.")
        return (param["pack"], param["value"])

    if "bytes" in param:
        return base64.b64decode(param["bytes"].encode("ascii"))

    raise ValueError(f"param must have 'ptr', 'scalar', 'tma_desc', "
                     f"'pack', or 'bytes', got: {sorted(param)}")



def refuse_cooperative_param_bytes(params, *, label: str) -> None:
    """A cooperative launch passes each row as one kernelParams argument, so a {'bytes'} image that
    packs several parameters would leave the rest unset. run_cubin and profile_cubin both refuse it
    before dispatch, as KernelScope's run does."""
    if any(isinstance(p, dict) and "bytes" in p for p in params or ()):
        raise ValueError(
            f"{label} is a {{'bytes'}} parameter image and cooperative=true: a cooperative launch "
            "passes each row as one kernelParams argument, so an image that packs several "
            "parameters would leave the rest unset (cooperative_param_bytes); a cooperative "
            "launch takes one row per kernel parameter, and a struct passed by value goes as "
            "one {'pack': ...} row")


def resolve_concrete_steps(serialized_steps: list[dict], session) -> list[dict]:
    """Resolve kernel_mode()'s pre-evaluated steps (isolated_kernel_mode._deserialize_steps)
    through the same _resolve_step."""
    ctx: dict[str, int] = {}
    steps = []
    for i, spec in enumerate(serialized_steps):
        try:
            step = _resolve_step(spec, ctx, session)
            steps.append(step)
        except (SafeEvalError, ValueError, KeyError) as exc:
            raise ValueError(f"Error resolving step[{i}]: {exc}") from exc
    return steps
