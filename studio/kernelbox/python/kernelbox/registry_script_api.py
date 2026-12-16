"""Torch-free public helpers for custom submit_plan registry scripts, run by the hardened Modal CPU
exporter. A script defines direct payloads or a registry shaped like torch_graph's::

    from kernelbox.registry_script_api import *

    OPS = {"add": op(kernel=KERNEL_SOURCE, outputs=1, plan=make_plan(launch(
        [input_ptr(0), input_ptr(1), output_ptr(0), u32("n")], threads="n")))}

Only JSON-compatible payload data leaves the exporter; local-only keys are ignored."""
from __future__ import annotations

import copy
import json
import random
import re
from collections.abc import Mapping, Sequence
from typing import Any


_MAX_KERNEL_SOURCE_BYTES = 100 * 1024
_MAX_KERNEL_SOURCE_TOTAL_BYTES = _MAX_KERNEL_SOURCE_BYTES * 4
_MAX_PLAN_BYTES = 256 * 1024
_MAX_PLAN_STEPS = 64
_MAX_PARAMS_PER_STEP = 256  # kernelbox.mcp.validate's value (test-pinned)
_MAX_CUSTOM_PAYLOADS = 512
_TASK_NAME_RE = re.compile(r"^[A-Za-z0-9_./:-]{1,128}$")


def ptr(kind: str, idx: int = 0, *, offset: int | str | None = None
        ) -> dict[str, Any]:
    """Return a submit_plan pointer parameter."""
    if kind not in {"input", "output", "scratch"}:
        raise ValueError("ptr kind must be 'input', 'output', or 'scratch'")
    out: dict[str, Any] = {"ptr": kind, "idx": int(idx)}
    if offset is not None:
        out["offset"] = offset
    return out


def input_ptr(idx: int = 0, *, offset: int | str | None = None
              ) -> dict[str, Any]:
    return ptr("input", idx, offset=offset)


def output_ptr(idx: int = 0, *, offset: int | str | None = None
               ) -> dict[str, Any]:
    return ptr("output", idx, offset=offset)


def scratch_ptr(idx: int = 0, *, offset: int | str | None = None
                ) -> dict[str, Any]:
    return ptr("scratch", idx, offset=offset)


def scalar(dtype: str, value: int | float | bool | str) -> dict[str, Any]:
    out: dict[str, Any] = {"scalar": str(dtype)}
    if isinstance(value, str):
        out["expr"] = value
    else:
        out["value"] = value
    return out


def u32(value: int | str) -> dict[str, Any]:
    return scalar("uint32", value)


def i32(value: int | str) -> dict[str, Any]:
    return scalar("int32", value)


def i64(value: int | str) -> dict[str, Any]:
    return scalar("int64", value)


def f32(value: int | float | str) -> dict[str, Any]:
    return scalar("float32", value)


def f64(value: int | float | str) -> dict[str, Any]:
    return scalar("float64", value)


def launch(params: Sequence[Any] | None = None, *,
           kernel: int = 0,
           block: int | str = 256,
           threads: int | str | None = "n",
           grid: int | str | Sequence[Any] | None = None,
           smem: int | str | None = None,
           when: int | float | bool | str | None = None,
           path: str | None = None,
           vars: Mapping[str, Any] | None = None,
           clear_outputs: bool | None = None,
           sync: bool | None = None,
           cooperative: bool | None = None) -> dict[str, Any]:
    """One declarative launch step. ``cooperative=True`` launches with
    CU_LAUNCH_ATTRIBUTE_COOPERATIVE so ``this_grid().sync()`` is a real barrier; size the grid
    from ``num_sms`` (``grid="num_sms"``), as an oversized one fails to co-reside."""
    if threads is not None and grid is not None:
        raise ValueError("launch accepts either threads or grid, not both")
    step: dict[str, Any] = {
        "kernel": int(kernel),
        "block": block,
        "params": list(params or ()),
    }
    if threads is not None:
        step["threads"] = threads
    if grid is not None:
        step["grid"] = grid
    if smem is not None:
        step["smem"] = smem
    if when is not None and when is not True:
        step["when"] = when
    if path is not None:
        step["path"] = str(path)
    if vars:
        step["vars"] = dict(vars)
    if clear_outputs is not None:
        step["clear_outputs"] = bool(clear_outputs)
    if sync is not None:
        step["sync"] = bool(sync)
    if cooperative is not None:
        # Strict: bool("false") is True, hiding the type error from the validator.
        if not isinstance(cooperative, bool):
            raise TypeError(
                f"cooperative must be a bool, got {cooperative!r}")
        step["cooperative"] = cooperative
    return step


def make_plan(*steps: dict[str, Any] | Sequence[dict[str, Any]],
              constants: Mapping[str, Any] | None = None,
              vars: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build a submit_plan dict from launch steps."""
    if len(steps) == 1 and isinstance(steps[0], Sequence) and not isinstance(
            steps[0], Mapping):
        step_list = list(steps[0])  # type: ignore[arg-type]
    else:
        step_list = list(steps)  # type: ignore[list-item]
    plan: dict[str, Any] = {"steps": step_list}
    if constants:
        plan["constants"] = dict(constants)
    if vars:
        plan["vars"] = dict(vars)
    return plan


def payload(*, name: str | None = None,
            task_name: str | None = None,
            kernel_source: str | list[str] | None = None,
            kernel: str | list[str] | None = None,
            plan: dict[str, Any],
            outputs: int | list[str] = 1,
            defines: dict[str, Any] | list[dict[str, Any] | None] | None = None,
            validation_overrides: dict[str, Any] | None = None,
            kernel_scratch_mib: int | None = None,
            one_off_task: dict[str, Any] | None = None,
            benchtime: float | None = None,
            debug: dict[str, Any] | bool | None = None) -> dict[str, Any]:
    """Build a direct submit_plan payload."""
    source = kernel_source if kernel_source is not None else kernel
    out: dict[str, Any] = {
        "task_name": task_name or (f"aten_{name}" if name else None),
        "kernel_source": source,
        "plan": plan,
        "outputs": outputs,
    }
    if name is not None:
        out["name"] = name
    if defines is not None:
        out["defines"] = defines
    if validation_overrides:
        out["validation_overrides"] = dict(validation_overrides)
    if kernel_scratch_mib is not None:
        out["kernel_scratch_mib"] = int(kernel_scratch_mib)
    if one_off_task is not None:
        out["one_off_task"] = copy.deepcopy(one_off_task)
    if benchtime is not None:
        out["benchtime"] = float(benchtime)
    if debug:
        out["debug"] = debug
    return out


def op(**kwargs: Any) -> dict[str, Any]:
    """Registry-entry shorthand. Extra local-only keys are ignored later."""
    return dict(kwargs)


def registry(*items: Mapping[str, Any], **named: Mapping[str, Any]
             ) -> list[dict[str, Any]] | dict[str, Mapping[str, Any]]:
    """Convenience container for custom scripts."""
    if items and named:
        raise ValueError("registry accepts positional items or named entries")
    if named:
        return dict(named)
    return [dict(item) for item in items]


def case(label: str, dims: Mapping[str, int], *, seed: int = 1,
         kind: str = "seed") -> dict[str, Any]:
    """One concrete one-off validation/benchmark case."""
    return {
        "label": str(label),
        "dims": {str(k): int(v) for k, v in dict(dims).items()},
        "seed": int(seed),
        "kind": str(kind),
    }


def input_spec(dtype: str, shape: Sequence[int | str], *,
               distribution: str = "randn",
               low: int | float | None = None,
               high: int | float | None = None,
               mean: float | None = None,
               std: float | None = None) -> dict[str, Any]:
    """Structured input generator spec for a one-off task."""
    out: dict[str, Any] = {
        "dtype": str(dtype),
        "shape": list(shape),
        "distribution": str(distribution),
    }
    if low is not None:
        out["low"] = low
    if high is not None:
        out["high"] = high
    if mean is not None:
        out["mean"] = float(mean)
    if std is not None:
        out["std"] = float(std)
    return out


def reference(*, kernel_source: str | list[str] | None = None,
              kernel: str | list[str] | None = None,
              plan: dict[str, Any],
              outputs: int | list[str] = 1,
              defines: dict[str, Any] | list[dict[str, Any] | None] | None = None,
              kernel_scratch_mib: int | None = None) -> dict[str, Any]:
    """Reference executable for one-off correctness."""
    out: dict[str, Any] = {
        "kernel_source": kernel_source if kernel_source is not None else kernel,
        "plan": copy.deepcopy(plan),
        "outputs": copy.deepcopy(outputs),
    }
    if defines is not None:
        out["defines"] = copy.deepcopy(defines)
    if kernel_scratch_mib is not None:
        out["kernel_scratch_mib"] = int(kernel_scratch_mib)
    return out


def one_off_task(*, name: str, title: str | None = None,
                 inputs: Sequence[Mapping[str, Any]],
                 outputs: int | list[str] = 1,
                 reference: Mapping[str, Any],
                 cases: Sequence[Mapping[str, Any]],
                 bench_cases: Sequence[Mapping[str, Any]] | None = None,
                 tolerances: Mapping[str, Any] | None = None,
                 kernel_type: str = "cuda") -> dict[str, Any]:
    """Structured one-off task spec; no Python leaves the CPU exporter."""
    return {
        "name": str(name),
        "title": str(title or name),
        "kernel_type": str(kernel_type),
        "inputs": [dict(item) for item in inputs],
        "outputs": copy.deepcopy(outputs),
        "reference": copy.deepcopy(dict(reference)),
        "cases": [dict(item) for item in cases],
        "bench_cases": (
            [dict(item) for item in bench_cases]
            if bench_cases is not None else None),
        "tolerances": copy.deepcopy(dict(tolerances or {})),
    }


def bf16_overrides(**kwargs: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "precision": "bf16",
        "depth": "adversarial",
        "seeds": [0, 1, 2, 3, 7, 11],
        "random_seed_count": 2,
        "auto_fuzz_seeds": 2,
        "stable_amax": 4.0,
    }
    out.update(kwargs)
    return out


def export_from_namespace(
        namespace: Mapping[str, Any], *,
        ops_attr: str = "",
        pattern: str = "",
        names: str = "",
        limit: int = 0,
        repeat: int = 1,
        shuffle_seed: int = -1,
        benchtime: float = 1.0,
        validation_overrides: dict[str, Any] | None = None,
        debug: dict[str, Any] | bool | None = None,
        max_payloads: int = _MAX_CUSTOM_PAYLOADS,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Export selected payloads from an executed custom-registry namespace."""
    raw = _find_registry_object(namespace, ops_attr=ops_attr)
    rows = _registry_rows(raw)
    selected_rows = _select_rows(
        rows,
        pattern=str(pattern or ""),
        names=str(names or ""),
        limit=int(limit or 0),
        repeat=int(repeat or 1),
        shuffle_seed=int(shuffle_seed),
    )
    if len(selected_rows) > max_payloads:
        raise ValueError(
            f"custom registry selected too many payloads: "
            f"{len(selected_rows)} > {max_payloads}; use names/pattern/limit")
    selected: list[str] = []
    payloads: list[dict[str, Any]] = []
    for name, entry in selected_rows:
        payload_dict = entry_to_payload(
            name,
            entry,
            benchtime=float(benchtime),
            validation_overrides=validation_overrides,
            debug=debug,
        )
        _validate_payload(payload_dict, label=name)
        selected.append(name)
        payloads.append(payload_dict)
    return selected, payloads


def entry_to_payload(
        name: str,
        entry: Mapping[str, Any],
        *,
        benchtime: float = 1.0,
        validation_overrides: dict[str, Any] | None = None,
        debug: dict[str, Any] | bool | None = None) -> dict[str, Any]:
    """Lower one custom registry entry into a submit_plan payload."""
    if not isinstance(entry, Mapping):
        raise ValueError(f"entry {name!r} must be a dict-like object")
    source = entry.get("kernel_source", entry.get("kernel"))
    if isinstance(source, Mapping):
        source = source.get("source")
    task_name = entry.get("task_name") or f"aten_{name}"
    merged_validation = copy.deepcopy(entry.get("validation_overrides") or {})
    if validation_overrides:
        merged_validation.update(copy.deepcopy(validation_overrides))
    out: dict[str, Any] = {
        "task_name": task_name,
        "kernel_source": source,
        "plan": copy.deepcopy(entry.get("plan")),
        "outputs": copy.deepcopy(entry.get("outputs", 1)),
        "benchtime": float(entry.get("benchtime", benchtime)),
    }
    if entry.get("defines") is not None:
        out["defines"] = copy.deepcopy(entry.get("defines"))
    if entry.get("kernel_scratch_mib") is not None:
        out["kernel_scratch_mib"] = int(entry["kernel_scratch_mib"])
    if entry.get("one_off_task") is not None:
        out["one_off_task"] = copy.deepcopy(entry["one_off_task"])
    if merged_validation:
        out["validation_overrides"] = merged_validation
    if debug:
        out["debug"] = debug
    return out


def _find_registry_object(namespace: Mapping[str, Any], *,
                          ops_attr: str = "") -> Any:
    if ops_attr:
        if ops_attr not in namespace:
            raise ValueError(f"custom registry missing ops_attr {ops_attr!r}")
        raw = namespace[ops_attr]
        return raw() if callable(raw) else raw
    for key in (
            "PAYLOADS", "payloads", "REGISTRY", "OPS", "ops",
            "ENTRIES", "entries"):
        if key in namespace:
            raw = namespace[key]
            return raw() if callable(raw) else raw
    if "export_registry" in namespace and callable(namespace["export_registry"]):
        return namespace["export_registry"]()
    raw_registry = namespace.get("registry")
    if callable(raw_registry) and getattr(raw_registry, "__module__", None) != __name__:
        return raw_registry()
    raise ValueError(
        "custom registry source must define one of PAYLOADS, REGISTRY, "
        "OPS, ENTRIES, registry(), entries(), or export_registry()")


def _registry_rows(raw: Any) -> list[tuple[str, Mapping[str, Any]]]:
    if isinstance(raw, Mapping):
        rows: list[tuple[str, Mapping[str, Any]]] = []
        for key, value in raw.items():
            if not isinstance(key, str):
                raise ValueError("custom registry mapping keys must be strings")
            if not isinstance(value, Mapping):
                raise ValueError(
                    f"custom registry entry {key!r} must be a dict")
            rows.append((_strip_aten_prefix(key), value))
        return rows
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        rows = []
        for idx, value in enumerate(raw):
            if not isinstance(value, Mapping):
                raise ValueError(
                    f"custom registry entry {idx} must be a dict")
            name = value.get("name") or value.get("_name")
            if not name:
                task_name = str(value.get("task_name") or "")
                name = task_name[5:] if task_name.startswith("aten_") else (
                    task_name or f"item_{idx}")
            rows.append((_strip_aten_prefix(str(name)), value))
        return rows
    raise ValueError(
        "custom registry object must be a dict mapping or list of dicts")


def _select_rows(rows: list[tuple[str, Mapping[str, Any]]], *,
                 pattern: str,
                 names: str,
                 limit: int,
                 repeat: int,
                 shuffle_seed: int) -> list[tuple[str, Mapping[str, Any]]]:
    if repeat <= 0 or repeat > 64:
        raise ValueError("repeat must be in [1, 64]")
    if limit < 0:
        raise ValueError("limit must be >= 0")
    exact = _parse_names(names)
    selected = list(rows)
    if exact:
        selected = [row for row in selected if row[0] in exact]
    if pattern:
        selected = [
            row for row in selected
            if _pattern_matches(pattern, row[0],
                                str(row[1].get("task_name") or ""))
        ]
    if shuffle_seed >= 0:
        rng = random.Random(shuffle_seed)
        rng.shuffle(selected)
    if limit > 0:
        selected = selected[:limit]
    return selected * repeat


def _parse_names(names: str) -> set[str]:
    out: set[str] = set()
    for part in re.split(r"[\s,]+", names.strip()):
        if part:
            out.add(_strip_aten_prefix(part))
    return out


def _strip_aten_prefix(name: str) -> str:
    return name[5:] if name.startswith("aten_") else name


def _pattern_matches(pattern: str, *texts: str) -> bool:
    if any(pattern in text or pattern in f"aten_{text}" for text in texts):
        return True
    try:
        regex = re.compile(pattern)
    except re.error:
        return False
    return any(regex.search(text) or regex.search(f"aten_{text}")
               for text in texts)


def _validate_payload(payload_dict: dict[str, Any], *, label: str) -> None:
    task_name = payload_dict.get("task_name")
    if not isinstance(task_name, str) or not _TASK_NAME_RE.fullmatch(task_name):
        raise ValueError(f"{label}: task_name must be a safe non-empty string")
    _validate_kernel_source(payload_dict.get("kernel_source"), label=label)
    plan = payload_dict.get("plan")
    if not isinstance(plan, dict):
        raise ValueError(f"{label}: plan must be a dict")
    try:
        plan_bytes = len(json.dumps(plan, default=str).encode("utf-8"))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(
            f"{label}: plan is not JSON serializable: {exc}") from exc
    if plan_bytes > _MAX_PLAN_BYTES:
        raise ValueError(
            f"{label}: plan too large: {plan_bytes} bytes "
            f"(max {_MAX_PLAN_BYTES})")
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{label}: plan must have a non-empty steps list")
    if len(steps) > _MAX_PLAN_STEPS:
        raise ValueError(
            f"{label}: plan.steps too long: {len(steps)} "
            f"> max {_MAX_PLAN_STEPS}")
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"{label}: plan.steps[{idx}] must be a dict")
        params = step.get("params")
        if isinstance(params, list) and len(params) > _MAX_PARAMS_PER_STEP:
            raise ValueError(
                f"{label}: plan.steps[{idx}].params too long: "
                f"{len(params)} > max {_MAX_PARAMS_PER_STEP}")
    outputs = payload_dict.get("outputs", 1)
    if isinstance(outputs, bool) or not isinstance(outputs, (int, list)):
        raise ValueError(f"{label}: outputs must be int or list[str]")
    if isinstance(outputs, list) and not all(isinstance(item, str)
                                            for item in outputs):
        raise ValueError(f"{label}: outputs list entries must be strings")
    if payload_dict.get("one_off_task") is not None:
        _validate_one_off_task(payload_dict["one_off_task"], label=label)
    _json_roundtrip(payload_dict, label=label)


def _validate_one_off_task(value: Any, *, label: str) -> None:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label}: one_off_task must be a dict")
    name = value.get("name")
    if not isinstance(name, str) or not _TASK_NAME_RE.fullmatch(name):
        raise ValueError(f"{label}: one_off_task.name must be safe non-empty str")
    inputs = value.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise ValueError(f"{label}: one_off_task.inputs must be a non-empty list")
    cases = value.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{label}: one_off_task.cases must be a non-empty list")
    if len(cases) > 256:
        raise ValueError(f"{label}: one_off_task.cases too long")
    bench_cases = value.get("bench_cases")
    if bench_cases is not None and not isinstance(bench_cases, list):
        raise ValueError(f"{label}: one_off_task.bench_cases must be a list")
    ref = value.get("reference")
    if not isinstance(ref, Mapping):
        raise ValueError(f"{label}: one_off_task.reference must be a dict")
    _validate_kernel_source(ref.get("kernel_source"), label=f"{label}: reference")
    if not isinstance(ref.get("plan"), dict):
        raise ValueError(f"{label}: one_off_task.reference.plan must be a dict")
    _json_roundtrip(value, label=f"{label}: one_off_task")


def _validate_kernel_source(value: Any, *, label: str) -> None:
    if isinstance(value, str):
        sources = [value]
    elif isinstance(value, list) and value and all(isinstance(src, str)
                                                   for src in value):
        sources = value
    else:
        raise ValueError(
            f"{label}: kernel_source/kernel must be a non-empty str "
            "or list[str]")
    total = 0
    for idx, source in enumerate(sources):
        size = len(source.encode("utf-8"))
        total += size
        if not source:
            raise ValueError(f"{label}: kernel_source[{idx}] is empty")
        if size > _MAX_KERNEL_SOURCE_BYTES:
            raise ValueError(
                f"{label}: kernel_source[{idx}] too large: {size} bytes "
                f"(max {_MAX_KERNEL_SOURCE_BYTES})")
    if total > _MAX_KERNEL_SOURCE_TOTAL_BYTES:
        raise ValueError(
            f"{label}: kernel_source total too large: {total} bytes "
            f"(max {_MAX_KERNEL_SOURCE_TOTAL_BYTES})")


def _json_roundtrip(value: Any, *, label: str) -> None:
    try:
        json.loads(json.dumps(value))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(
            f"{label}: exported payload is not JSON data: {exc}") from exc
