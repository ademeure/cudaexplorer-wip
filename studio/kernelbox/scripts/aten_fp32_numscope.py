#!/usr/bin/env python3
"""Generate numscope reports for FP32 ATen registry CUDA kernels.

This is intentionally FP32-only: candidate outputs come from the CUDA kernels in
``kernelbox.ref_kernels.registry`` and references come from the same
registry entry's FP32 PyTorch/ATen reference callable. Optionally, the report
can also compute an FP64 PyTorch/ATen reference, exposing both the raw FP64
values and their FP32 round-to-nearest image for same-page comparison modes.
BF16 and alternate candidate registries are not involved.

Run on Linux with a CUDA GPU (the KernelBox environment: ``uv sync`` in studio/kernelbox).

Aggregate analysis is subsampled for speed: the per-case pass/fail gate always
runs on full tensors, but the concatenated per-op bundles fed to the numscope
report phases (compare/save_html/to_dict) are capped at
``--analysis-sample-numel`` elements per output (default 1,000,000; 0 restores
the old unsampled behavior). All mismatch and non-finite positions are
retained exactly up to half the cap (worst-|difference| first beyond that), so
worst-ULP, pathology, and mismatch counts stay exact whenever mismatches fit
in half the cap; only the bulk matching distribution is a seeded-uniform
sample. Sampling provenance is recorded per output in
``meta["analysis_sample"]`` and as a ``sampled`` flag on the op summary row.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import signal
import sys
import time
import traceback
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

# kernelbox resolves through the KernelBox environment; numscope is the package in studio/numscope.
_STUDIO = Path(__file__).resolve().parents[2]
if str(_STUDIO) not in sys.path:
    sys.path.insert(0, str(_STUDIO))

import numscope  # noqa: E402
from kernelbox.registry_ref import output_names as _output_names  # noqa: E402
from kernelbox.safe_eval import safe_eval  # noqa: E402
from kernelbox.case_validators import resolve_case_tol, verify_nan_aware  # noqa: E402
from kernelbox.runner_and_capture import iter_input_tensors  # noqa: E402
from kernelbox.dev import KernelSession  # noqa: E402
from kernelbox.launch_plan import resolve_plan, validate_plan  # noqa: E402
from kernelbox.ref_kernels.aten_tasks import HIDDEN_PREFIX, load_module  # noqa: E402
from kernelbox.ref_kernels.registry import OPS  # noqa: E402
from kernelbox.ref_kernels.registry_dsl import registry_candidate  # noqa: E402


def _parse_csv(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _op_names(raw: str) -> list[str]:
    if not raw:
        return sorted(OPS)
    wanted = [part.removeprefix("aten_") for part in _parse_csv(raw)]
    missing = [name for name in wanted if name not in OPS]
    if missing:
        raise SystemExit(f"unknown registry ops: {', '.join(missing)}")
    return wanted


def _next_power_of_two(value: int) -> int:
    value = max(1, int(value))
    return 1 << (value - 1).bit_length()


def _power2_shape(base: tuple[int, ...], *, cap: int) -> tuple[int, ...] | None:
    if not base:
        return None
    out = []
    changed = False
    for dim in base:
        dim = int(dim)
        candidate = _next_power_of_two(dim)
        if candidate == dim:
            candidate = dim * 2
        candidate = max(1, min(int(cap), int(candidate)))
        out.append(candidate)
        changed = changed or candidate != dim
    return tuple(out) if changed else None


def _is_power2ish_shape(shape: tuple[int, ...]) -> bool:
    dims = [int(dim) for dim in shape if int(dim) > 1]
    return bool(dims) and all((dim & (dim - 1)) == 0 for dim in dims)


def _is_weird_shape(shape: tuple[int, ...]) -> bool:
    return any(int(dim) > 1 and (int(dim) & (int(dim) - 1)) != 0 for dim in shape)


def _aspect_score(shape: tuple[int, ...]) -> float:
    dims = [int(dim) for dim in shape if int(dim) > 1]
    if len(dims) < 2:
        return 1.0
    return max(dims) / max(1, min(dims))


def _diverse_shape_order(
    entry: dict[str, Any],
    shapes: list[tuple[int, ...]],
) -> list[tuple[int, ...]]:
    """Order shapes for diversity (tiny, base, large, power-of-two, odd, skinny/fat
    buckets, then by log distance), so deep reports cover regimes.
    """
    unique = list(dict.fromkeys(tuple(int(x) for x in shape) for shape in shapes))
    if len(unique) <= 2:
        return unique

    def elems(shape: tuple[int, ...]) -> int:
        return int(_estimated_elements(entry, shape))

    def add(out: list[tuple[int, ...]], shape: tuple[int, ...] | None) -> None:
        if shape is not None and shape not in out:
            out.append(shape)

    by_size = sorted(unique, key=elems)
    base = unique[0]
    out: list[tuple[int, ...]] = []
    add(out, base)
    add(out, by_size[-1])
    add(out, by_size[0])
    add(out, next((s for s in by_size if elems(s) >= max(1, elems(base) * 16)), None))
    add(out, next((s for s in by_size if elems(s) >= max(1, elems(base) * 4)), None))
    add(out, next((s for s in unique if _is_power2ish_shape(s)), None))
    add(out, next((s for s in unique if _is_weird_shape(s)), None))
    add(out, max(unique, key=lambda s: (_aspect_score(s), elems(s))))

    selected_sizes = [elems(s) for s in out]
    def distance_key(shape: tuple[int, ...]) -> tuple[float, int]:
        size = max(1, elems(shape))
        if selected_sizes:
            dist = min(abs(math.log2(size / max(1, other))) for other in selected_sizes)
        else:
            dist = 0.0
        return (dist + (0.25 if _is_weird_shape(shape) else 0.0), size)

    while len(out) < len(unique):
        remaining = [s for s in unique if s not in out]
        shape = max(remaining, key=distance_key)
        add(out, shape)
        selected_sizes.append(elems(shape))
    return out


def _shape_context(entry: dict[str, Any], shape: tuple[int, ...]) -> dict[str, int | float]:
    keys = list(entry.get("dims") or {})
    ctx: dict[str, int | float] = {
        str(key): int(value) for key, value in zip(keys, shape)
    }
    ctx.update({
        str(key): value
        for key, value in (entry.get("params") or {}).items()
        if isinstance(value, (int, float))
    })
    for key, expr in (entry.get("derived") or {}).items():
        if isinstance(expr, (int, float)):
            ctx[str(key)] = expr
        else:
            ctx[str(key)] = safe_eval(str(expr), ctx)
    return ctx


def _estimated_elements(entry: dict[str, Any], shape: tuple[int, ...]) -> int:
    exprs = tuple(entry.get("case_size_exprs") or ())
    if not exprs:
        return math.prod(max(1, int(dim)) for dim in shape)
    try:
        ctx = _shape_context(entry, shape)
        return sum(max(1, int(safe_eval(str(expr), ctx))) for expr in exprs)
    except Exception:
        return math.prod(max(1, int(dim)) for dim in shape)


def _satisfies_constraints(entry: dict[str, Any], shape: tuple[int, ...]) -> bool:
    constraints = tuple(entry.get("constraints") or ())
    if not constraints:
        return True
    try:
        ctx = _shape_context(entry, shape)
    except Exception:
        return False
    for item in constraints:
        expr = getattr(item, "expr", item)
        try:
            if not bool(safe_eval(str(expr), ctx)):
                return False
        except Exception:
            return False
    return True


def _select_shapes(entry: dict[str, Any], hidden: Any, *, max_shapes: int, include_perf: bool,
                   include_power2: bool, power2_cap: int,
                   max_shape_numel: int) -> list[tuple[int, ...]]:
    shapes: list[tuple[int, ...]] = []
    fuzz_shapes = list(getattr(hidden, "fuzz_shapes", ()) or ())
    bench_shapes = list(getattr(hidden, "bench_shapes", ()) or ())

    def full() -> bool:
        return max_shapes > 0 and len(shapes) >= max_shapes

    def add(shape: Any, *, required: bool = False) -> None:
        if full():
            return
        try:
            tup = tuple(int(dim) for dim in shape)
        except TypeError:
            return
        estimate = _estimated_elements(entry, tup)
        if not required and not _satisfies_constraints(entry, tup):
            return
        if (
            max_shape_numel > 0
            and estimate > max_shape_numel
            and not required
        ):
            return
        if tup not in shapes:
            shapes.append(tup)

    if fuzz_shapes:
        add(fuzz_shapes[0], required=True)
    elif bench_shapes:
        add(bench_shapes[0], required=True)

    if include_power2 and shapes and not full():
        pow2 = _power2_shape(shapes[0], cap=power2_cap)
        if pow2 is not None:
            add(pow2)

    if include_perf and not full():
        for shape in bench_shapes[:1]:
            add(shape)

    remaining = []
    for shape in fuzz_shapes[1:]:
        try:
            tup = tuple(int(dim) for dim in shape)
        except TypeError:
            continue
        if tup not in shapes and tup not in remaining:
            remaining.append(tup)
    for shape in _diverse_shape_order(entry, remaining):
        add(shape)
        if full():
            break
    return shapes


def _variant_tags(entry: dict[str, Any]) -> list[str | None]:
    variants = []
    for idx, raw in enumerate(entry.get("semantic_variants") or ()):
        if isinstance(raw, dict):
            variants.append(str(raw.get("tag") or f"variant_{idx}"))
    return variants or [None]


_SPECIAL_PROFILES = ("base", "no_nan", "posinf", "neginf", "finite", "outliers")


def _normalize_special_profiles(raw: list[str] | None) -> list[str]:
    profiles = [str(x).strip() for x in (raw or ["base"]) if str(x).strip()]
    if not profiles:
        profiles = ["base"]
    bad = sorted(set(profiles) - set(_SPECIAL_PROFILES))
    if bad:
        raise ValueError(
            f"unknown special profile(s) {bad}; expected one of {_SPECIAL_PROFILES}"
        )
    # Keep base first if present, then preserve caller order without duplicates.
    out = []
    for item in ["base", *profiles]:
        if item in profiles and item not in out:
            out.append(item)
    return out


def _make_cases(entry: dict[str, Any], hidden: Any, *, max_shapes: int,
                seeds: list[int], include_perf: bool, include_power2: bool,
                power2_cap: int, max_shape_numel: int,
                input_regime: str = "all",
                balanced_case_types: bool = True,
                special_profiles: list[str] | None = None) -> list[dict[str, Any]]:
    shapes = _select_shapes(
        entry, hidden, max_shapes=max_shapes, include_perf=include_perf,
        include_power2=include_power2, power2_cap=power2_cap,
        max_shape_numel=max_shape_numel)
    cases = []
    variants = _variant_tags(entry)
    seed_values = [int(seed) for seed in seeds]
    profiles = _normalize_special_profiles(special_profiles)

    def include_seed(seed: int) -> bool:
        if input_regime == "finite-random" and int(seed) == 0:
            return False
        if input_regime == "special" and int(seed) != 0:
            return False
        return True

    def profiles_for_seed(seed: int) -> list[str]:
        return profiles if int(seed) == 0 else ["base"]

    def add_case(
        variant: str | None,
        shape: tuple[int, ...],
        seed: int,
        special_profile: str = "base",
    ) -> None:
        key = (variant, shape, int(seed), special_profile)
        if key in seen:
            return
        if not include_seed(seed):
            return
        seen.add(key)
        case = {
            "shape": list(shape),
            "estimated_elements": _estimated_elements(entry, shape),
            "seed": int(seed),
            "variant": variant,
            "special_profile": special_profile,
        }
        label_bits = [f"shape={list(shape)}", f"seed={int(seed)}"]
        if variant is not None:
            label_bits.append(f"variant={variant}")
        if special_profile != "base":
            label_bits.append(f"special={special_profile}")
        case["label"] = " ".join(label_bits)
        cases.append(case)

    seen = set()
    if balanced_case_types and shapes:
        special_seeds = [seed for seed in seed_values if seed == 0]
        finite_seeds = [seed for seed in seed_values if seed != 0]
        for variant in variants:
            if special_seeds:
                for profile in profiles_for_seed(special_seeds[0]):
                    add_case(variant, shapes[0], special_seeds[0], profile)
            if finite_seeds:
                add_case(variant, shapes[0], finite_seeds[0])
        # Shape probes come before extra seed depth, giving
        # time-budgeted runs early runtime-scaling evidence.
        probe_seeds = []
        if finite_seeds:
            probe_seeds.append(finite_seeds[0])
        if special_seeds:
            probe_seeds.append(special_seeds[0])
        for shape in shapes[1:]:
            for seed in probe_seeds:
                for variant in variants:
                    for profile in profiles_for_seed(seed):
                        add_case(variant, shape, seed, profile)

    for shape in shapes:
        for seed in seed_values:
            for variant in variants:
                for profile in profiles_for_seed(seed):
                    add_case(variant, shape, seed, profile)
    return cases


def _diverse_case_order(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order cases so caps preserve shape/variant/input-regime diversity."""
    shapes = []
    variants = []
    profiles = []
    seeds = []
    for case in cases:
        shape = tuple(case["shape"])
        variant = case.get("variant")
        profile = str(case.get("special_profile") or "base")
        seed = int(case.get("seed") or 0)
        if shape not in shapes:
            shapes.append(shape)
        if variant not in variants:
            variants.append(variant)
        if profile not in profiles:
            profiles.append(profile)
        if seed not in seeds:
            seeds.append(seed)

    seed_priority = [0] + [seed for seed in seeds if seed != 0]
    profile_priority = [
        "base",
        "outliers",
        "no_nan",
        "posinf",
        "neginf",
        "finite",
        *profiles,
    ]
    round_keys = []
    for seed in seed_priority:
        if seed == 0:
            for profile in profile_priority:
                if profile in profiles:
                    round_keys.append((seed, profile))
        else:
            round_keys.append((seed, "base"))

    by_key: dict[tuple[tuple[int, ...], Any, int, str], dict[str, Any]] = {}
    for case in cases:
        by_key[
            (
                tuple(case["shape"]),
                case.get("variant"),
                int(case.get("seed") or 0),
                str(case.get("special_profile") or "base"),
            )
        ] = case

    out = []
    seen: set[int] = set()

    def add_case(
        shape: tuple[int, ...],
        variant: Any,
        seed: int,
        profile: str,
    ) -> None:
        case = by_key.get((shape, variant, seed, profile))
        if case is not None and id(case) not in seen:
            out.append(case)
            seen.add(id(case))

    # Front-load coverage rows so a capped deep report still shows every shape, both seed
    # regimes and the seed-0 special profiles.
    if shapes and variants and round_keys:
        first_variant = variants[0]
        first_shape = shapes[0]
        for shape in shapes:
            for seed, profile in round_keys:
                add_case(shape, first_variant, seed, profile)
        for variant in variants:
            for seed, profile in round_keys[:2]:
                add_case(first_shape, variant, seed, profile)
        for seed, profile in round_keys:
            add_case(first_shape, first_variant, seed, profile)

    for shape in shapes:
        for variant in variants:
            for seed, profile in round_keys:
                add_case(shape, variant, seed, profile)
    for case in cases:
        if id(case) not in seen:
            out.append(case)
            seen.add(id(case))
    return out


_DEPTH_PRESETS = {
    "standard": {
        "seeds": [0, 1, 2],
        "special_profiles": ["base"],
        "max_shapes": 3,
        "max_shape_numel": 2_000_000,
        "scatter_max": 1500,
        "scatter_random": 0,
        "save_case_reports": False,
        "include_perf_shape": False,
    },
    "deep": {
        "seeds": [0, 1, 2, 3, 4, 5],
        "special_profiles": ["base", "no_nan", "posinf", "neginf", "outliers"],
        "max_shapes": 8,
        "max_shape_numel": 4_000_000,
        "scatter_max": 30_000,
        "scatter_random": 5_000,
        "save_case_reports": True,
        "include_perf_shape": True,
    },
    "exhaustive": {
        "seeds": list(range(10)),
        "special_profiles": ["base", "no_nan", "posinf", "neginf", "finite", "outliers"],
        "max_shapes": 12,
        "max_shape_numel": 16_000_000,
        "scatter_max": 100_000,
        "scatter_random": 20_000,
        "save_case_reports": True,
        "include_perf_shape": True,
    },
}


def _apply_depth_preset(args: argparse.Namespace) -> None:
    preset = _DEPTH_PRESETS[args.depth]
    for key, value in preset.items():
        if key == "save_case_reports":
            setattr(args, key, bool(getattr(args, key)) or bool(value))
        elif key == "include_perf_shape":
            setattr(args, key, bool(getattr(args, key)) or bool(value))
        elif getattr(args, key) is None:
            setattr(args, key, list(value) if isinstance(value, list) else value)
    mult = float(getattr(args, "html_sample_multiplier", 1.0) or 1.0)
    if mult != 1.0:
        for key in (
            "scatter_max",
            "scatter_random",
            "case_scatter_max",
            "case_scatter_random",
        ):
            value = getattr(args, key, None)
            if value is not None:
                setattr(args, key, max(0, int(math.ceil(int(value) * mult))))


def _budget_state(args: argparse.Namespace, started: float) -> dict[str, Any] | None:
    if int(args.time_budget_s or 0) <= 0:
        return None
    reserve = int(args.processing_reserve_s or 0)
    return {
        "started": float(started),
        "budget_s": int(args.time_budget_s),
        "reserve_s": reserve,
        "case_times": [],
        "case_records": [],
        "stopped_by_time_budget": False,
        "stop_reason": None,
    }


def _fit_case_time_model(records: list[dict[str, Any]]) -> dict[str, float]:
    if not records:
        return {
            "intercept_s": 1.0,
            "s_per_element": 0.0,
            "observed_min_elements": 0.0,
            "observed_max_elements": 0.0,
            "observed_avg_s": 1.0,
        }
    xs = [float(max(1, rec["estimated_elements"])) for rec in records]
    ys = [float(rec["seconds"]) for rec in records]
    avg_x = sum(xs) / len(xs)
    avg_y = sum(ys) / len(ys)
    if len(set(xs)) >= 2:
        var = sum((x - avg_x) ** 2 for x in xs)
        cov = sum((x - avg_x) * (y - avg_y) for x, y in zip(xs, ys))
        slope = max(0.0, cov / var) if var > 0 else 0.0
        intercept = max(0.02, avg_y - slope * avg_x)
    else:
        slope = 0.0
        intercept = avg_y
    return {
        "intercept_s": float(intercept),
        "s_per_element": float(slope),
        "observed_min_elements": float(min(xs)),
        "observed_max_elements": float(max(xs)),
        "observed_avg_s": float(avg_y),
    }


def _predict_case_seconds(budget: dict[str, Any], next_case: dict[str, Any]) -> float:
    records = list(budget.get("case_records") or ())
    model = _fit_case_time_model(records)
    next_elements = float(max(1, next_case.get("estimated_elements") or 1))
    pred = model["intercept_s"] + model["s_per_element"] * next_elements
    # Before seeing several sizes, scale conservatively for a larger shape; sqrt keeps
    # overhead-dominated ops from over-reserving.
    max_seen = model["observed_max_elements"]
    if records and model["s_per_element"] == 0.0 and max_seen > 0:
        pred = model["observed_avg_s"] * max(1.0, math.sqrt(next_elements / max_seen))
    return max(0.01, float(pred))


def _should_start_case(
    budget: dict[str, Any] | None,
    *,
    min_cases: int,
    next_case: dict[str, Any] | None = None,
    safety_factor: float = 1.35,
) -> tuple[bool, str | None]:
    if budget is None:
        return True, None
    elapsed = time.monotonic() - budget["started"]
    remaining = float(budget["budget_s"]) - elapsed
    if len(budget["case_times"]) < int(min_cases):
        return remaining > float(budget["reserve_s"]), (
            None if remaining > float(budget["reserve_s"])
            else "time budget exhausted before minimum case count"
        )
    if next_case is None:
        pred_case = (
            sum(budget["case_times"]) / len(budget["case_times"])
            if budget["case_times"] else 1.0
        )
    else:
        pred_case = _predict_case_seconds(budget, next_case)
    needed = max(pred_case * float(safety_factor), 0.25) + float(budget["reserve_s"])
    if remaining <= needed:
        return False, (
            f"remaining {remaining:.1f}s <= estimated next case+reserve {needed:.1f}s "
            f"(pred_case={pred_case:.2f}s, safety={safety_factor:.2f}, "
            f"reserve={budget['reserve_s']}s)"
        )
    return True, None


def _variant_case(case: dict[str, Any]) -> dict[str, Any] | None:
    if case.get("variant") is None:
        return None
    return {"variant": case["variant"]}


def _hidden_launch_context(hidden: Any, inputs: list[torch.Tensor]) -> dict[str, Any] | None:
    fn = getattr(hidden, "launch_context", None)
    if fn is None:
        return None
    ctx = fn(inputs)
    if ctx is None:
        return None
    if not isinstance(ctx, dict):
        raise ValueError(f"launch_context returned {type(ctx).__name__}, expected dict")
    return ctx


class PlanRunner:
    def __init__(self, candidate: dict[str, Any]):
        src = candidate["kernel_source"]
        if isinstance(src, dict):
            src = src["source"]
        validate_plan(candidate["plan"])
        self.plan = candidate["plan"]
        self.session = KernelSession(
            outputs=candidate.get("outputs", 1),
            kernel_source=src,
            defines=candidate.get("defines"),
            kernel_scratch_mib=int(candidate.get("kernel_scratch_mib") or 0),
            # reference kernels measured against ATen, which computes without fast math
            math="ieee",
        )

    def close(self) -> None:
        self.session.close()

    def run(self, inputs: Any, hidden: Any) -> list[torch.Tensor]:
        tensor_inputs = iter_input_tensors(inputs)
        extra_context = _hidden_launch_context(hidden, list(tensor_inputs))
        norm_inputs, out_specs, n, _, _, _, _ = \
            self.session._resolve_inputs_and_outputs(
                tensor_inputs, output_context=extra_context,
                output_vars=self.plan.get("vars"))
        self.session._ensure_persistent_layout(
            list(norm_inputs), out_specs, n,
            scratch_mib=self.session._user_scratch_mib)
        steps = resolve_plan(
            self.plan, self.session, list(norm_inputs), out_specs, n,
            extra_context=extra_context)
        result = self.session.run_steps(
            steps, *norm_inputs, output_context=extra_context,
            output_vars=self.plan.get("vars"))
        if isinstance(result, torch.Tensor):
            return [result]
        return list(result)


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, torch.Tensor):
        return [value]
    return list(value)


def _to_fp64_inputs(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.double() if value.dtype == torch.float32 else value
    if isinstance(value, list):
        return [_to_fp64_inputs(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_fp64_inputs(item) for item in value)
    return value


def _profile_tensor(tensor: torch.Tensor, profile: str) -> torch.Tensor:
    if profile == "base" or not torch.is_floating_point(tensor):
        return tensor
    out = tensor.clone()
    zero = torch.zeros((), dtype=out.dtype, device=out.device)
    one = torch.ones((), dtype=out.dtype, device=out.device)
    if profile == "no_nan":
        return torch.where(torch.isnan(out), zero, out)
    if profile == "posinf":
        out = torch.where(torch.isnan(out), zero, out)
        return torch.where(torch.isneginf(out), -one, out)
    if profile == "neginf":
        out = torch.where(torch.isnan(out), zero, out)
        return torch.where(torch.isposinf(out), one, out)
    if profile == "finite":
        out = torch.where(torch.isnan(out), zero, out)
        out = torch.where(torch.isposinf(out), one, out)
        return torch.where(torch.isneginf(out), -one, out)
    if profile == "outliers":
        out = torch.where(torch.isnan(out), zero, out)
        out = torch.where(torch.isposinf(out), one, out)
        out = torch.where(torch.isneginf(out), -one, out)
        if out.numel() == 0:
            return out
        idx = torch.arange(out.numel(), device=out.device).reshape(out.shape)
        mask = (idx % 97 == 0) | (idx % 193 == 17)
        exp = (6 + (idx % 9)).to(torch.float32)
        sign = torch.where((idx % 2) == 0, torch.ones_like(exp), -torch.ones_like(exp))
        mag = torch.pow(torch.full(out.shape, 2.0, dtype=torch.float32, device=out.device), exp)
        extreme = (sign * mag).to(out.dtype)
        return torch.where(mask, extreme, out)
    raise ValueError(f"unknown special profile {profile!r}")


def _apply_special_profile(value: Any, profile: str) -> Any:
    if profile == "base":
        return value
    if isinstance(value, torch.Tensor):
        return _profile_tensor(value, profile)
    if isinstance(value, list):
        return [_apply_special_profile(item, profile) for item in value]
    if isinstance(value, tuple):
        return tuple(_apply_special_profile(item, profile) for item in value)
    return value


def _variant_context(entry: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    tag = case.get("variant")
    if tag is None:
        return {}
    for idx, spec in enumerate(entry.get("semantic_variants") or ()):
        if not isinstance(spec, dict):
            continue
        spec_tag = str(spec.get("tag") or f"variant_{idx}")
        if spec_tag == str(tag):
            return dict(spec.get("context") or {})
    return {}


def _case_context(entry: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    context = dict(entry.get("params") or {})
    context.update(_variant_context(entry, case))
    return context


def _resolve_output_shape(
    entry: dict[str, Any],
    output_idx: int,
    dims: dict[str, int | float],
    flat_len: int,
) -> tuple[int, ...] | None:
    specs = tuple(entry.get("output_specs") or ())
    if output_idx >= len(specs):
        return None
    raw_shape = getattr(specs[output_idx], "shape", None)
    if not raw_shape:
        return None
    shape: list[int] = []
    for part in raw_shape:
        if isinstance(part, int):
            value = part
        elif isinstance(part, float):
            value = int(part)
        elif str(part) in dims:
            value = int(dims[str(part)])
        else:
            value = int(safe_eval(str(part), dims))
        if value < 0:
            return None
        shape.append(int(value))
    logical = tuple(shape)
    if not logical or math.prod(logical) != int(flat_len):
        return None
    return logical


def _output_position_axes(
    entry: dict[str, Any],
    output_idx: int,
    output_name: str,
    dims: dict[str, int | float],
    flat_len: int,
    case: dict[str, Any],
    op_name: str,
) -> dict[str, torch.Tensor]:
    """Logical output coordinates for concatenated reports: local_pos is the flat index
    within a case, and these axes keep the tensor dimensions after concatenation.
    """
    shape = _resolve_output_shape(entry, output_idx, dims, flat_len)
    if not shape or len(shape) <= 1:
        return {}
    idx = torch.arange(int(flat_len), dtype=torch.int64)
    axes: dict[str, torch.Tensor] = {}
    coords: list[torch.Tensor] = []
    for dim, size in enumerate(shape):
        stride = math.prod(shape[dim + 1:]) if dim + 1 < len(shape) else 1
        coord = (idx // int(stride)) % int(size)
        coords.append(coord)
        axes[f"out_dim{dim}"] = coord.to(torch.float32)

    context = _variant_context(entry, case)
    axis_value = context.get("CUM_AXIS")
    if axis_value is not None:
        axis = int(axis_value)
        if axis < 0:
            axis += len(shape)
        if 0 <= axis < len(coords):
            label = "cumulative_axis_pos" if op_name in {"cumsum", "cumprod"} else "op_axis_pos"
            axes[label] = coords[axis].to(torch.float32)
            other = [i for i in range(len(coords)) if i != axis]
            if len(other) == 1:
                axes["non_cumulative_axis_pos"] = coords[other[0]].to(torch.float32)
    return {
        f"{axis_name}:{output_name}": values
        for axis_name, values in axes.items()
    }


def _normalize_reduction_axes(raw_axes: Any, ndim: int) -> tuple[int, ...]:
    if raw_axes is None or ndim <= 0:
        return ()
    if isinstance(raw_axes, (tuple, list)):
        values = raw_axes
    else:
        values = (raw_axes,)
    axes: list[int] = []
    for raw in values:
        try:
            axis = int(raw)
        except (TypeError, ValueError):
            continue
        if axis < 0:
            axis += ndim
        if 0 <= axis < ndim and axis not in axes:
            axes.append(axis)
    return tuple(axes)


def _variant_dim_axes(case: dict[str, Any], ndim: int) -> tuple[int, ...]:
    """Best-effort fallback for variants that encode dims only in their tag."""
    tag = str(case.get("variant") or "")
    match = re.search(r"(?:^|_)dim_(.+?)_keepdim", tag)
    if not match:
        return ()
    axes: list[int] = []
    for token in match.group(1).split("_"):
        if not token:
            continue
        if token.startswith("neg") and token[3:].isdigit():
            raw_axis = -int(token[3:])
        elif token.isdigit():
            raw_axis = int(token)
        else:
            continue
        if raw_axis < 0:
            raw_axis += ndim
        if 0 <= raw_axis < ndim and raw_axis not in axes:
            axes.append(raw_axis)
    return tuple(axes)


def _reduction_axes(entry: dict[str, Any], case: dict[str, Any], ndim: int) -> tuple[int, ...]:
    context = _case_context(entry, case)
    for key in ("SUM_AXIS", "RED_AXIS", "VAR_AXIS", "ARG_AXIS", "ANY_AXIS"):
        axes = _normalize_reduction_axes(context.get(key), ndim)
        if axes:
            return axes
    return _variant_dim_axes(case, ndim)


def _flatten_matching(values: torch.Tensor, flat_len: int) -> torch.Tensor | None:
    flat = values.detach().reshape(-1).cpu()
    if int(flat.numel()) != int(flat_len):
        return None
    return flat


def _input_slice_summary_axes(
    entry: dict[str, Any],
    output_name: str,
    flat_len: int,
    case: dict[str, Any],
    input_tensors: list[torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Per-output summaries of the input slice each reduction output comes from (raw inputs
    become axes only when they align 1:1).
    """
    axes: dict[str, torch.Tensor] = {}
    if flat_len <= 0:
        return axes

    for input_name, tensor in _tensor_name_map(entry, input_tensors).items():
        if not torch.is_tensor(tensor) or not torch.is_floating_point(tensor):
            continue
        if tensor.ndim <= 0:
            continue
        reduce_axes = _reduction_axes(entry, case, int(tensor.ndim))
        if not reduce_axes:
            continue
        reduce_dims = tuple(int(axis) for axis in reduce_axes)
        reduction_size = math.prod(int(tensor.shape[axis]) for axis in reduce_dims)
        source = tensor.detach().cpu().to(torch.float64)
        finite = torch.isfinite(source)
        summaries: dict[str, torch.Tensor] = {
            "slice_sum": torch.sum(source, dim=reduce_dims),
            "slice_mean": torch.mean(source, dim=reduce_dims),
            "slice_min": torch.amin(source, dim=reduce_dims),
            "slice_max": torch.amax(source, dim=reduce_dims),
            "slice_absmax": torch.amax(torch.abs(source), dim=reduce_dims),
            "slice_rms": torch.sqrt(torch.mean(source * source, dim=reduce_dims)),
            "finite_count": torch.sum(finite, dim=reduce_dims).to(torch.float64),
            "nan_count": torch.sum(torch.isnan(source), dim=reduce_dims).to(torch.float64),
            "posinf_count": torch.sum(torch.isposinf(source), dim=reduce_dims).to(torch.float64),
            "neginf_count": torch.sum(torch.isneginf(source), dim=reduce_dims).to(torch.float64),
            "reduction_size": torch.full(
                tuple(int(dim) for idx, dim in enumerate(tensor.shape) if idx not in reduce_axes),
                float(reduction_size),
                dtype=torch.float64,
            ),
        }
        for suffix, values in summaries.items():
            flat = _flatten_matching(values, flat_len)
            if flat is None:
                continue
            axes[f"{input_name}_{suffix}:{output_name}"] = flat
    return axes


def _tensor_name_map(entry: dict[str, Any], inputs: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    names = list(entry.get("tensor_names") or ())
    if len(names) < len(inputs):
        names.extend(f"in{idx}" for idx in range(len(names), len(inputs)))
    return {str(name): tensor for name, tensor in zip(names, inputs)}


def _cat_parts(parts: dict[str, list[torch.Tensor]]) -> dict[str, torch.Tensor]:
    out = {}
    for name, tensors in parts.items():
        flats = [t.detach().reshape(-1).cpu() for t in tensors]
        out[name] = torch.cat(flats) if len(flats) > 1 else flats[0]
    return out


def _analysis_mismatch_mask(cand: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Positions that must survive subsampling: NaN-aware disagreements plus every
    non-finite position on either side.
    """
    mismatch = cand != ref
    if cand.is_floating_point():
        mismatch |= ~torch.isfinite(cand)
        if ref.is_floating_point():
            mismatch |= torch.isnan(cand) ^ torch.isnan(ref)
    if ref.is_floating_point():
        mismatch |= ~torch.isfinite(ref)
    return mismatch


def _seeded_fill_to_cap(
    keep: torch.Tensor,
    length: int,
    cap: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """keep plus a seeded-uniform sample of [0, length) to exactly cap indices, sorted and
    unique; keep is never dropped.
    """
    selected = keep.to(torch.int64)
    for _ in range(16):
        need = cap - int(selected.numel())
        if need <= 0:
            break
        draw = torch.randint(
            0, length, (2 * need + 16,), dtype=torch.int64, generator=generator)
        merged = torch.unique(torch.cat([selected, draw]))
        if int(merged.numel()) <= cap:
            selected = merged
            continue
        # Trim surplus from the new draws only.
        keep_lookup = torch.zeros(length, dtype=torch.bool)
        keep_lookup[keep] = True
        new_vals = merged[~keep_lookup[merged]]
        order = torch.randperm(int(new_vals.numel()), generator=generator)
        selected = torch.cat([keep, new_vals[order[: cap - int(keep.numel())]]])
        break
    return torch.sort(selected).values


def _subsample_bundles(
    candidate_bundle: dict[str, torch.Tensor],
    reference_bundle: dict[str, torch.Tensor],
    fp64_refs: dict[str, torch.Tensor] | None,
    fp64_raw_refs: dict[str, torch.Tensor] | None,
    input_bundle: dict[str, torch.Tensor] | None,
    *,
    cap: int,
    scatter_seed: int,
    op_name: str,
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor] | None,
    dict[str, torch.Tensor] | None,
    dict[str, torch.Tensor] | None,
    dict[str, dict[str, Any]],
]:
    """Cap each output's bundle at cap elements before the linear analysis phases: all
    mismatch/non-finite positions (up to cap

    2, worst |difference| first) plus a seeded-uniform fill, so
    worst-ULP, pathology and mismatch counts stay exact when
    mismatches fit. The pass/fail gate already ran on full tensors.

    Alignment contract: compare_outputs aligns arrays to outputs positionally by length,
    so every same-length array across all five bundle dicts gets the identical index.
    Per-name indices would misattribute input axes.
    """
    unchanged = (
        candidate_bundle, reference_bundle, fp64_refs, fp64_raw_refs,
        input_bundle, {},
    )
    if cap <= 0:
        return unchanged
    by_len: dict[int, list[str]] = {}
    for name, tensor in candidate_bundle.items():
        length = int(tensor.numel())
        if length > cap:
            by_len.setdefault(length, []).append(name)
    if not by_len:
        return unchanged

    seed = (int(scatter_seed) + zlib.crc32(f"aten_{op_name}".encode())) % (2**31 - 1)
    generator = torch.Generator().manual_seed(seed)
    mismatch_budget = max(1, cap // 2)
    sample_meta: dict[str, dict[str, Any]] = {}
    index_by_len: dict[int, torch.Tensor] = {}

    for length, names in sorted(by_len.items()):
        union_mask = torch.zeros(length, dtype=torch.bool)
        name_masks: dict[str, torch.Tensor] = {}
        for name in names:
            cand = candidate_bundle[name].reshape(-1)
            ref = reference_bundle.get(name)
            if ref is not None and int(ref.numel()) == length:
                mask = _analysis_mismatch_mask(cand, ref.reshape(-1))
            else:
                mask = torch.zeros(length, dtype=torch.bool)
            name_masks[name] = mask
            union_mask |= mask
        positions = union_mask.nonzero(as_tuple=False).reshape(-1)
        if int(positions.numel()) > mismatch_budget:
            # Over budget: keep the worst mismatches (non-finite ranks as +inf).
            score = torch.zeros(int(positions.numel()), dtype=torch.float64)
            for name in names:
                cand = candidate_bundle[name].reshape(-1)[positions]
                ref = reference_bundle[name].reshape(-1)[positions]
                diff = torch.nan_to_num(
                    (cand.to(torch.float64) - ref.to(torch.float64)).abs(),
                    nan=float("inf"), posinf=float("inf"),
                )
                score = torch.maximum(score, diff)
            keep = positions[torch.topk(score, mismatch_budget).indices]
        else:
            keep = positions
        idx = _seeded_fill_to_cap(keep, length, cap, generator)
        index_by_len[length] = idx
        selected_mask = torch.zeros(length, dtype=torch.bool)
        selected_mask[idx] = True
        for name in names:
            mask = name_masks[name]
            total = int(mask.sum())
            retained = int((mask & selected_mask).sum())
            sample_meta[name] = {
                "cap": int(cap),
                "original_numel": int(length),
                "sampled_numel": int(idx.numel()),
                "mismatches_total": total,
                "mismatches_retained": retained,
                "retained_all_mismatches": bool(retained == total),
                "seed": int(seed),
            }

    sampled_bundles: list[dict[str, torch.Tensor] | None] = []
    for bundle in (candidate_bundle, reference_bundle, fp64_refs,
                   fp64_raw_refs, input_bundle):
        if bundle is None:
            sampled_bundles.append(None)
            continue
        out: dict[str, torch.Tensor] = {}
        for name, tensor in bundle.items():
            idx = index_by_len.get(int(tensor.numel()))
            out[name] = tensor.reshape(-1)[idx] if idx is not None else tensor
        sampled_bundles.append(out)
    return (*sampled_bundles, sample_meta)  # type: ignore[return-value]


def _align_preserve_dtype(out: torch.Tensor, exp: torch.Tensor):
    if exp is None:
        return None, None, {"skipped": "expected None"}
    if out is None:
        return None, None, {"error": "actual None"}
    note = None
    if out.shape != exp.shape:
        if out.numel() >= exp.numel():
            note = {
                "output_shape_before_align": [int(dim) for dim in out.shape],
                "expected_shape": [int(dim) for dim in exp.shape],
                "alignment": "flatten_slice_reshape_to_expected",
            }
            out = out.flatten()[:exp.numel()].reshape(exp.shape)
        else:
            return None, None, {
                "error": "output buffer too small",
                "output_numel": int(out.numel()),
                "expected_numel": int(exp.numel()),
                "output_shape": [int(dim) for dim in out.shape],
                "expected_shape": [int(dim) for dim in exp.shape],
            }
    return out, exp, note


def _case_summary(report: numscope.MultiOutputReport) -> dict[str, Any]:
    summary = report.summary()
    return {
        "headline": summary.get("headline"),
        "worst_output": summary.get("worst_output"),
        "outputs": {
            name: {
                "dtype": out.get("dtype"),
                "n": out.get("n"),
                "p99_ulp": (
                    out.get("ulp", {}).get("p99")
                    if isinstance(out.get("ulp"), dict) else None
                ),
                "pathologies": out.get("pathology_count"),
                "mismatches": out.get("n_mismatch"),
            }
            for name, out in (summary.get("outputs") or {}).items()
        },
    }


def _write_index(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    links = []
    for row in rows:
        report = row.get("report_html")
        if report:
            links.append(
                f"<tr><td><a href='reports/{Path(report).name}'>{row['op']}</a></td>"
                f"<td>{row['status']}</td><td>{row.get('cases_passed', 0)}/"
                f"{row.get('cases_total', 0)}</td><td>{row.get('headline', '')}</td></tr>"
            )
        else:
            links.append(
                f"<tr><td>{row['op']}</td><td>{row['status']}</td>"
                f"<td>{row.get('cases_passed', 0)}/{row.get('cases_total', 0)}</td>"
                f"<td>{row.get('error', '')}</td></tr>"
            )
    html = """<!doctype html><meta charset="utf-8">
<title>ATen FP32 numscope reports</title>
<style>
body{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;margin:24px;color:#1b1f24}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border-bottom:1px solid #d8dee4;padding:6px 8px;text-align:left;vertical-align:top}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
</style>
<h1>ATen FP32 numscope reports</h1>
<p>CUDA registry kernels compared against FP32 PyTorch/ATen registry references.</p>
<table><tr><th>op</th><th>status</th><th>cases</th><th>headline / error</th></tr>
""" + "\n".join(links) + "\n</table>\n"
    (out_dir / "index.html").write_text(html)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.=-]+", "_", value)
    return value.strip("_")[:180] or "case"


def _run_op_with_timeout(op_name: str, *, out_dir: Path,
                         args: argparse.Namespace) -> dict[str, Any]:
    timeout_s = int(args.op_timeout_s or 0)
    if timeout_s <= 0:
        return run_op(op_name, out_dir=out_dir, args=args)

    def _raise_timeout(signum, frame):  # type: ignore[no-untyped-def]
        del signum, frame
        raise TimeoutError(f"aten_{op_name} exceeded {timeout_s}s")

    previous = signal.signal(signal.SIGALRM, _raise_timeout)
    signal.alarm(timeout_s)
    try:
        return run_op(op_name, out_dir=out_dir, args=args)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def run_op(op_name: str, *, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    budget = _budget_state(args, started)
    entry = OPS[op_name]
    hidden = load_module(f"{HIDDEN_PREFIX}{op_name}")
    seeds = [int(seed) for seed in args.seeds]
    cases = _make_cases(
        entry, hidden, max_shapes=args.max_shapes, seeds=seeds,
        include_perf=args.include_perf_shape,
        include_power2=not args.no_power2_shape,
        power2_cap=args.power2_cap,
        max_shape_numel=args.max_shape_numel,
        input_regime=args.input_regime,
        balanced_case_types=not args.no_balanced_case_types,
        special_profiles=args.special_profiles)
    cases = _diverse_case_order(cases)
    if int(args.max_cases or 0) > 0:
        cases = cases[: int(args.max_cases)]
    if not cases:
        raise RuntimeError("no legal numscope cases selected")

    validation_cases = []
    validation_seen = set()
    for case in cases:
        validation_key = (
            tuple(case["shape"]),
            int(case["seed"]),
            case.get("variant"),
        )
        if validation_key in validation_seen:
            continue
        validation_seen.add(validation_key)
        validation_cases.append({
            "shape": case["shape"],
            "seed": case["seed"],
            **({"variant": case["variant"]} if case["variant"] is not None else {}),
        })
    candidate = registry_candidate(
        op_name, entry,
        validation_overrides={
            "fuzz_shapes": [case["shape"] for case in cases],
            "bench_shapes": [case["shape"] for case in cases],
            "cases": validation_cases,
        },
    )
    runner = PlanRunner(candidate)

    cand_parts: dict[str, list[torch.Tensor]] = defaultdict(list)
    ref_parts: dict[str, list[torch.Tensor]] = defaultdict(list)
    fp64_ref_parts: dict[str, list[torch.Tensor]] = defaultdict(list)
    fp64_raw_ref_parts: dict[str, list[torch.Tensor]] = defaultdict(list)
    input_parts: dict[str, list[torch.Tensor]] = defaultdict(list)
    case_rows = []
    case_timings = []
    phase_totals: dict[str, float] = defaultdict(float)
    failures = []
    output_names: list[str] | None = None
    shape_ids: dict[tuple[int, ...], int] = {}
    profile_ids: dict[str, int] = {}
    profile_timing = bool(getattr(args, "profile_timing", False))
    op_atol = getattr(hidden, "atol", 1e-5)
    op_rtol = getattr(hidden, "rtol", op_atol)
    op_fuzz_atol = getattr(hidden, "fuzz_atol", op_atol)
    op_fuzz_rtol = getattr(hidden, "fuzz_rtol", op_rtol)

    def record_phase(case_phase: dict[str, float], name: str, started_at: float) -> None:
        elapsed = time.monotonic() - started_at
        case_phase[name] = case_phase.get(name, 0.0) + elapsed
        phase_totals[name] += elapsed

    try:
        for case_index, case in enumerate(cases):
            should_start, stop_reason = _should_start_case(
                budget,
                min_cases=args.min_cases,
                next_case=case,
                safety_factor=args.budget_safety_factor,
            )
            if not should_start:
                if budget is not None:
                    budget["stopped_by_time_budget"] = True
                    budget["stop_reason"] = stop_reason
                break
            case_started = time.monotonic()
            case_phase: dict[str, float] = {}
            shape = tuple(int(dim) for dim in case["shape"])
            shape_id = shape_ids.setdefault(shape, len(shape_ids))
            seed = int(case["seed"])
            special_profile = str(case.get("special_profile") or "base")
            profile_id = profile_ids.setdefault(special_profile, len(profile_ids))
            phase_started = time.monotonic()
            variant_case = _variant_case(case)
            ref_inputs = _apply_special_profile(
                hidden.inputs(shape, seed, variant_case),
                special_profile,
            )
            ref_input_tensors = iter_input_tensors(ref_inputs)
            cand_inputs = _apply_special_profile(
                hidden.inputs(shape, seed, variant_case),
                special_profile,
            )
            record_phase(case_phase, "inputs", phase_started)
            phase_started = time.monotonic()
            ref_result = hidden.expected(ref_inputs)
            expected, case_atol, case_rtol = resolve_case_tol(
                ref_result, seed, op_atol, op_fuzz_atol, op_rtol, op_fuzz_rtol)
            record_phase(case_phase, "fp32_reference", phase_started)
            fp64_expected_list = None
            if args.compare_fp64_aten:
                phase_started = time.monotonic()
                fp64_ref_result = hidden.expected(_to_fp64_inputs(ref_inputs))
                fp64_expected, _, _ = resolve_case_tol(
                    fp64_ref_result, seed, op_atol, op_fuzz_atol, op_rtol, op_fuzz_rtol)
                fp64_expected_list = _as_list(fp64_expected)
                record_phase(case_phase, "fp64_reference", phase_started)
            phase_started = time.monotonic()
            actual = runner.run(cand_inputs, hidden)
            record_phase(case_phase, "candidate_cuda", phase_started)
            phase_started = time.monotonic()
            expected_list = _as_list(expected)
            if output_names is None:
                output_names = _output_names(entry, len(expected_list))
            has_nonempty_expected = any(
                item is not None
                and int(getattr(item, "numel", lambda: 0)()) > 0
                for item in expected_list
            )
            if has_nonempty_expected:
                ok, msg = verify_nan_aware(
                    actual, expected_list, atol=case_atol, rtol=case_rtol)
            else:
                ok, msg = True, "SKIP empty expected outputs"
            if not ok:
                failures.append({"case": case["label"], "error": msg})

            aligned_cand = {}
            aligned_ref = {}
            skipped_outputs = []
            for idx, (cand_tensor, ref_tensor) in enumerate(zip(actual, expected_list)):
                name = output_names[idx]
                if ref_tensor is None:
                    skipped_outputs.append({"output": name, "reason": "expected_none"})
                    continue
                if int(getattr(ref_tensor, "numel", lambda: 0)()) == 0:
                    skipped_outputs.append({"output": name, "reason": "empty_reference"})
                    continue
                if int(getattr(cand_tensor, "numel", lambda: 0)()) == 0:
                    skipped_outputs.append({"output": name, "reason": "empty_candidate"})
                    continue
                cand_aligned, ref_aligned, note = _align_preserve_dtype(
                    cand_tensor, ref_tensor)
                if cand_aligned is None or ref_aligned is None:
                    failures.append({
                        "case": case["label"],
                        "output": name,
                        "error": "alignment_failed",
                        "detail": note,
                    })
                    continue
                cand_copy = cand_aligned.detach().cpu().clone()
                ref_copy = ref_aligned.detach().cpu().clone()
                cand_parts[name].append(cand_copy)
                ref_parts[name].append(ref_copy)
                if (
                    fp64_expected_list is not None
                    and idx < len(fp64_expected_list)
                    and fp64_expected_list[idx] is not None
                ):
                    fp64_aligned, _, fp64_note = _align_preserve_dtype(
                        fp64_expected_list[idx], ref_tensor)
                    if fp64_aligned is None:
                        failures.append({
                            "case": case["label"],
                            "output": name,
                            "error": "fp64_reference_alignment_failed",
                            "detail": fp64_note,
                        })
                    elif int(getattr(fp64_aligned, "numel", lambda: 0)()) > 0:
                        fp64_raw_ref_parts[name].append(
                            fp64_aligned.detach().cpu().to(torch.float64).clone()
                        )
                        fp64_ref_parts[name].append(
                            fp64_aligned.detach().cpu().to(torch.float32).clone()
                        )
                flat_len = int(cand_copy.numel())
                input_parts[f"case_id:{name}"].append(
                    torch.full((flat_len,), float(case_index), dtype=torch.float32))
                input_parts[f"shape_id:{name}"].append(
                    torch.full((flat_len,), float(shape_id), dtype=torch.float32))
                input_parts[f"seed:{name}"].append(
                    torch.full((flat_len,), float(seed), dtype=torch.float32))
                input_parts[f"special_profile_id:{name}"].append(
                    torch.full((flat_len,), float(profile_id), dtype=torch.float32))
                input_parts[f"local_pos:{name}"].append(
                    torch.arange(flat_len, dtype=torch.float32))
                for axis_name, values in _output_position_axes(
                    entry,
                    idx,
                    name,
                    _shape_context(entry, shape),
                    flat_len,
                    case,
                    op_name,
                ).items():
                    input_parts[axis_name].append(values)
                for axis_name, values in _input_slice_summary_axes(
                    entry,
                    name,
                    flat_len,
                    case,
                    ref_input_tensors,
                ).items():
                    input_parts[axis_name].append(values)
                aligned_cand[name] = cand_copy
                aligned_ref[name] = ref_copy
            aligned_numels = {int(tensor.numel()) for tensor in aligned_cand.values()}
            for name, tensor in _tensor_name_map(entry, ref_input_tensors).items():
                if int(tensor.numel()) in aligned_numels:
                    input_parts[name].append(tensor.detach().cpu().clone())
            record_phase(case_phase, "verify_align_collect", phase_started)

            case_report = None
            output_numels = {name: int(tensor.numel()) for name, tensor in aligned_cand.items()}
            output_shapes = {
                name: [int(dim) for dim in tensor.shape]
                for name, tensor in aligned_cand.items()
            }
            need_case_report = bool(
                aligned_cand and (
                    args.save_case_reports
                    or getattr(args, "case_summaries", False)
                )
            )
            case_path = None
            if need_case_report:
                phase_started = time.monotonic()
                case_report = numscope.compare_outputs(
                    aligned_cand,
                    aligned_ref,
                    op=f"{op_name} {case['label']}",
                    names=list(aligned_cand),
                    inputs={
                        name: tensor.detach().cpu().clone()
                        for name, tensor in _tensor_name_map(entry, ref_input_tensors).items()
                    },
                    floors=[],
                )
                record_phase(case_phase, "case_compare", phase_started)
                if args.save_case_reports:
                    phase_started = time.monotonic()
                    case_dir = out_dir / "reports" / "cases" / op_name
                    case_dir.mkdir(parents=True, exist_ok=True)
                    case_path = case_dir / f"{_slug(case['label'])}.html"
                    numscope.save_html(
                        case_report,
                        case_path,
                        scatter_max=args.case_scatter_max or args.scatter_max,
                        scatter_random=args.case_scatter_random,
                        scatter_seed=args.scatter_seed,
                    )
                    record_phase(case_phase, "case_html", phase_started)
            case_rows.append({
                "op": op_name,
                "case_id": case_index,
                "case": case["label"],
                "shape": case["shape"],
                "shape_id": shape_id,
                "estimated_elements": case["estimated_elements"],
                "seed": seed,
                "variant": case.get("variant"),
                "special_profile": special_profile,
                "special_profile_id": profile_id,
                "run_count": 1,
                "output_numels": output_numels,
                "output_shapes": output_shapes,
                "total_output_elements": int(sum(output_numels.values())),
                "passed": bool(ok),
                "verify_message": msg,
                "skipped_outputs": skipped_outputs,
                "numscope": (
                    _case_summary(case_report)
                    if case_report is not None else None
                ),
                "case_report_html": (
                    str(case_path.relative_to(out_dir))
                    if case_report is not None and args.save_case_reports
                    else None
                ),
            })
            del ref_inputs, cand_inputs, actual, expected_list
            torch.cuda.empty_cache()
            elapsed_case = time.monotonic() - case_started
            if profile_timing:
                timing_row = {
                    "case_id": case_index,
                    "seconds": float(elapsed_case),
                    "estimated_elements": int(case["estimated_elements"]),
                    "shape": list(case["shape"]),
                    "seed": int(seed),
                    "variant": case.get("variant"),
                    "special_profile": special_profile,
                    "phases": {
                        key: round(float(value), 6)
                        for key, value in sorted(case_phase.items())
                    },
                    "label": case["label"],
                }
                case_timings.append(timing_row)
                print(
                    "[timing] "
                    f"case={case_index} seconds={elapsed_case:.4f} "
                    f"elems={case['estimated_elements']} "
                    f"shape={list(case['shape'])} seed={seed} "
                    f"variant={case.get('variant')} profile={special_profile} "
                    + " ".join(
                        f"{key}={value:.4f}"
                        for key, value in sorted(case_phase.items())
                    ),
                    flush=True,
                )
            if budget is not None:
                budget["case_times"].append(elapsed_case)
                budget["case_records"].append({
                    "seconds": float(elapsed_case),
                    "estimated_elements": int(case["estimated_elements"]),
                    "shape": list(case["shape"]),
                    "seed": int(seed),
                    "variant": case.get("variant"),
                    "special_profile": special_profile,
                    "label": case["label"],
                })

        if not cand_parts:
            raise RuntimeError("no comparable outputs captured")

        aggregate_timings: dict[str, float] = {}
        aggregate_started = time.monotonic()
        fp64_refs = _cat_parts(fp64_ref_parts) if fp64_ref_parts else None
        fp64_raw_refs = _cat_parts(fp64_raw_ref_parts) if fp64_raw_ref_parts else None
        candidate_bundle = _cat_parts(cand_parts)
        reference_bundle = _cat_parts(ref_parts)
        input_bundle = _cat_parts(input_parts) if input_parts else None
        aggregate_timings["concatenate"] = time.monotonic() - aggregate_started

        # Bounded analysis sampling: the pass/fail gate already ran per case, and mismatch
        # retention keeps headline stats exact.
        aggregate_started = time.monotonic()
        (
            candidate_bundle,
            reference_bundle,
            fp64_refs,
            fp64_raw_refs,
            input_bundle,
            analysis_sample_meta,
        ) = _subsample_bundles(
            candidate_bundle,
            reference_bundle,
            fp64_refs,
            fp64_raw_refs,
            input_bundle,
            cap=int(getattr(args, "analysis_sample_numel", 0) or 0),
            scatter_seed=int(getattr(args, "scatter_seed", 0) or 0),
            op_name=op_name,
        )
        aggregate_timings["analysis_sample"] = time.monotonic() - aggregate_started

        fp64_ref_label = "FP64 aten (rounded to FP32)"
        fp64_raw_ref_label = "FP64 aten (raw)"
        extra_refs = {}
        if fp64_refs:
            extra_refs[fp64_ref_label] = fp64_refs
        if fp64_raw_refs:
            extra_refs[fp64_raw_ref_label] = fp64_raw_refs
        aggregate_started = time.monotonic()
        report = numscope.compare_outputs(
            candidate_bundle,
            reference_bundle,
            op=f"aten_{op_name} fp32 CUDA vs fp32 aten",
            names=list(cand_parts),
            inputs=input_bundle,
            floors=[],
            refs=extra_refs or None,
        )
        aggregate_timings["aggregate_compare"] = time.monotonic() - aggregate_started
        if fp64_refs:
            aggregate_started = time.monotonic()
            baseline_refs = reference_bundle
            for name, out_report in report.outputs.items():
                if not hasattr(out_report, "series") or name not in fp64_refs:
                    continue
                baseline = baseline_refs[name]
                fp64_ref = fp64_refs[name]
                out_report.series["FP32 aten"] = numscope.compare_arrays(
                    baseline,
                    fp64_ref,
                    out_report.candidate_dtype,
                    truth_label=fp64_ref_label,
                    shape=tuple(getattr(baseline, "shape", ()) or ()),
                )
                out_report.meta["comparison_focus"] = {
                    "baseline_series": "FP32 aten",
                    "reference": fp64_ref_label,
                    "round_reference_to_dtype": True,
                }
            aggregate_timings["fp64_focus"] = time.monotonic() - aggregate_started
        for name, out_report in report.outputs.items():
            if hasattr(out_report, "meta"):
                out_report.meta["cases"] = case_rows
                out_report.meta["special_seed"] = 0
                if name in analysis_sample_meta:
                    out_report.meta["analysis_sample"] = analysis_sample_meta[name]
        reports_dir = out_dir / "reports"
        json_dir = out_dir / "json"
        reports_dir.mkdir(parents=True, exist_ok=True)
        json_dir.mkdir(parents=True, exist_ok=True)
        html_path = reports_dir / f"{op_name}.html"
        json_path = json_dir / f"{op_name}.json"
        aggregate_started = time.monotonic()
        # Per-op HTML is the most expensive aggregate phase (~47%
        # of suite wall); 'fail' renders only non-pass ops.
        if args.per_op_html == "all" or (args.per_op_html == "fail" and failures):
            numscope.save_html(
                report,
                html_path,
                scatter_max=args.scatter_max,
                scatter_random=args.scatter_random,
                scatter_seed=args.scatter_seed,
                full_bins=args.full_bins != "none",
            )
        else:
            html_path = None
        aggregate_timings["html"] = time.monotonic() - aggregate_started
        summary = report.summary()
        aggregate_started = time.monotonic()
        if args.json_detail == "none":
            json_path = None
        else:
            json_payload = report.to_dict() if args.json_detail == "full" else summary
            json_path.write_text(
                json.dumps(_json_safe(json_payload), indent=2, sort_keys=True) + "\n"
            )
        aggregate_timings["json"] = time.monotonic() - aggregate_started

        return {
            "op": op_name,
            "status": "pass" if not failures else "fail",
            "cases_total": len(case_rows),
            "cases_passed": sum(1 for row in case_rows if row["passed"]),
            "failures": failures,
            "sampled": bool(analysis_sample_meta),
            "analysis_sample": analysis_sample_meta or None,
            "headline": summary.get("headline"),
            "worst_output": summary.get("worst_output"),
            "report_html": (
                str(html_path.relative_to(out_dir)) if html_path is not None else None
            ),
            "report_json": (
                str(json_path.relative_to(out_dir)) if json_path is not None else None
            ),
            "cases": case_rows,
            "timing": (
                {
                    "phase_totals_s": {
                        key: round(float(value), 6)
                        for key, value in sorted(phase_totals.items())
                    },
                    "aggregate_s": {
                        key: round(float(value), 6)
                        for key, value in sorted(aggregate_timings.items())
                    },
                    "case_timings": case_timings,
                }
                if profile_timing else None
            ),
            "time_budget": (
                {
                    "budget_s": budget["budget_s"],
                    "reserve_s": budget["reserve_s"],
                    "stopped_by_time_budget": budget["stopped_by_time_budget"],
                    "stop_reason": budget["stop_reason"],
                    "cases_attempted": len(case_rows),
                    "candidate_cases": len(cases),
                    "safety_factor": float(args.budget_safety_factor),
                    "case_time_model": _fit_case_time_model(
                        list(budget.get("case_records") or ())
                    ),
                    "case_times_s": [round(float(x), 4) for x in budget["case_times"]],
                    "case_records": [
                        {
                            **{k: v for k, v in rec.items() if k != "seconds"},
                            "seconds": round(float(rec["seconds"]), 4),
                        }
                        for rec in budget.get("case_records", [])
                    ],
                }
                if budget is not None else None
            ),
            "elapsed_s": round(time.monotonic() - started, 4),
        }
    finally:
        try:
            runner.close()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ops", default="", help="Comma-separated op names; default all.")
    parser.add_argument("--out", default="/tmp/aten_fp32_numscope")
    parser.add_argument(
        "--depth", choices=sorted(_DEPTH_PRESETS), default="standard",
        help=(
            "Validation/report preset. standard is the historical full-suite "
            "budget; deep/exhaustive increase shapes, seeds, scatter density, "
            "and save per-case reports unless explicitly overridden."
        ),
    )
    parser.add_argument("--seeds", default=None, type=lambda raw: [int(x) for x in _parse_csv(raw)])
    parser.add_argument(
        "--special-profiles",
        default=None,
        type=lambda raw: _normalize_special_profiles(_parse_csv(raw)),
        help=(
            "Comma-separated seed=0 special-value profiles. base leaves registry "
            "inputs unchanged; no_nan preserves infinities while replacing NaNs; "
            "posinf/neginf isolate one infinity sign; finite replaces all NaN/inf; "
            "outliers uses finite inputs with sparse bounded signed power-of-two outliers. "
            "Nonzero seeds always use base."
        ),
    )
    parser.add_argument("--max-shapes", type=int, default=None)
    parser.add_argument("--include-perf-shape", action="store_true")
    parser.add_argument("--no-power2-shape", action="store_true")
    parser.add_argument("--power2-cap", type=int, default=2048)
    parser.add_argument(
        "--input-regime", choices=("all", "finite-random", "special"),
        default="all",
        help=(
            "Case filter after seed expansion. seed=0 is the registry's special "
            "values case; finite-random keeps only nonzero seeds."
        ),
    )
    parser.add_argument(
        "--no-balanced-case-types", action="store_true",
        help=(
            "Disable the default case ordering that covers special seed=0 and "
            "finite-random seed>0 for each variant before adding more depth."
        ),
    )
    parser.add_argument(
        "--max-shape-numel", type=int, default=None,
        help=(
            "Maximum estimated input+output elements for optional report "
            "shapes. Estimates use registry case_size_exprs, not raw shape "
            "tuple products; the first legal shape is always kept."
        ),
    )
    parser.add_argument(
        "--op-timeout-s", type=int, default=600,
        help="Per-op timeout for full report generation; 0 disables it.",
    )
    parser.add_argument("--scatter-max", type=int, default=None)
    parser.add_argument(
        "--scatter-random", type=int, default=None,
        help="Random scatter points to mix into the deterministic uniform sample.",
    )
    parser.add_argument("--scatter-seed", type=int, default=0)
    parser.add_argument("--case-scatter-max", type=int, default=None)
    parser.add_argument("--case-scatter-random", type=int, default=0)
    parser.add_argument(
        "--time-budget-s", type=int, default=0,
        help=(
            "Best-effort wall-clock budget for this script's per-op case work. "
            "The runner stops before starting another case if the remaining "
            "budget is unlikely to cover the case plus final report processing."
        ),
    )
    parser.add_argument(
        "--processing-reserve-s", type=int, default=4,
        help="Seconds reserved inside --time-budget-s for aggregate HTML/JSON writing.",
    )
    parser.add_argument(
        "--min-cases", type=int, default=1,
        help="Minimum cases to attempt before the time-budget early-stop heuristic can stop.",
    )
    parser.add_argument(
        "--budget-safety-factor", type=float, default=1.35,
        help=(
            "Multiplier applied to the estimated next-case time before deciding "
            "whether it fits inside --time-budget-s plus processing reserve."
        ),
    )
    parser.add_argument(
        "--max-cases", type=int, default=0,
        help="Hard cap on selected cases per op after balanced ordering; 0 means no cap.",
    )
    parser.add_argument(
        "--analysis-sample-numel", type=int, default=1_000_000,
        help=(
            "Cap each output's per-op aggregate bundle at this many elements "
            "before the numscope analysis/report phases (which are linear in "
            "bundle size). All mismatch/non-finite positions are retained "
            "exactly up to half the cap (worst |difference| first beyond "
            "that); the rest is a seeded-uniform sample, so worst-ULP, "
            "pathology, and mismatch counts stay exact whenever mismatches "
            "fit in half the cap. The per-case pass/fail gate always runs on "
            "full tensors before sampling. 0 disables sampling (old "
            "unsampled behavior)."
        ),
    )
    parser.add_argument(
        "--html-sample-multiplier", type=float, default=1.0,
        help=(
            "Scale the preset HTML point-sample caps after applying --depth. "
            "Explicit --scatter-* values are also scaled, so use 1.0 when exact "
            "sample counts matter."
        ),
    )
    parser.add_argument(
        "--case-summaries", action="store_true",
        help=(
            "Build a numscope summary for each individual case. This is useful "
            "for debugging but expensive for large/deep runs; aggregate reports "
            "do not need it."
        ),
    )
    parser.add_argument(
        "--no-save-case-reports", action="store_true",
        help=(
            "Disable per-case HTML reports even for depth presets that normally "
            "enable them. The aggregate op report and case catalog are still saved."
        ),
    )
    parser.add_argument(
        "--per-op-html",
        choices=("all", "fail", "none"),
        default="all",
        help=(
            "Which ops get a per-op deep-dive HTML report. 'fail' renders "
            "them only for non-pass ops (the index, summary.json/csv and "
            "per-op JSON still cover every op) — HTML rendering is the "
            "dominant aggregate cost on full-registry runs."
        ),
    )
    parser.add_argument(
        "--profile-timing", action="store_true",
        help="Print and save per-case phase timings plus aggregate report timings.",
    )
    parser.add_argument(
        "--json-detail",
        choices=("full", "summary", "none"),
        default="full",
        help=(
            "JSON artifact detail. full preserves the historical LLM-facing "
            "payload; summary is much faster for large HTML-focused runs; none "
            "skips the per-op JSON artifact."
        ),
    )
    parser.add_argument(
        "--full-bins",
        choices=("priority", "none"),
        default="priority",
        help=(
            "How much full-data percentile curve data to embed in HTML. "
            "priority precomputes selected axes; none keeps full summary stats "
            "but lets the browser draw curves from the sampled point payload."
        ),
    )
    parser.add_argument(
        "--compare-fp64-aten", action="store_true",
        help=(
            "Also compute a PyTorch/ATen FP64 reference, expose both raw FP64 "
            "and rounded-to-FP32 references, and add same-page modes for "
            "CUDA-vs-FP64, FP32-ATen-vs-FP64, and CUDA-worse-than-FP32 focus. "
            "ULP remains on the FP32 grid."
        ),
    )
    parser.add_argument("--save-case-reports", action="store_true")
    parser.add_argument("--fail-on-error", action="store_true")
    args = parser.parse_args(argv)
    _apply_depth_preset(args)
    if args.no_save_case_reports:
        args.save_case_reports = False

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; run this on Modal/Linux, not macOS.")

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reports").mkdir(exist_ok=True)
    (out_dir / "json").mkdir(exist_ok=True)
    ops = _op_names(args.ops)
    started = time.monotonic()
    rows = []
    case_jsonl = out_dir / "cases.jsonl"
    with case_jsonl.open("w") as case_f:
        for idx, op_name in enumerate(ops, 1):
            print(f"[{idx}/{len(ops)}] aten_{op_name}", flush=True)
            try:
                row = _run_op_with_timeout(op_name, out_dir=out_dir, args=args)
            except Exception as exc:
                row = {
                    "op": op_name,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=20),
                    "cases_total": 0,
                    "cases_passed": 0,
                }
            rows.append(row)
            for case in row.get("cases") or []:
                case_f.write(json.dumps(_json_safe(case), sort_keys=True) + "\n")
            case_f.flush()
            print(
                f"  {row['status']} cases={row.get('cases_passed', 0)}/"
                f"{row.get('cases_total', 0)} {row.get('headline') or row.get('error', '')}",
                flush=True,
            )

    summary = {
        "generated_by": "scripts/aten_fp32_numscope.py",
        "candidate": "kernelbox.ref_kernels.registry FP32 CUDA kernels",
        "reference": "registry FP32 PyTorch/ATen reference callable",
        "op_count": len(ops),
        "elapsed_s": round(time.monotonic() - started, 4),
        "status_counts": dict(sorted({
            status: sum(1 for row in rows if row["status"] == status)
            for status in {row["status"] for row in rows}
        }.items())),
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n")
    with (out_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "op", "status", "cases_passed", "cases_total",
                "worst_output", "headline", "report_html", "elapsed_s", "error",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: row.get(key, "")
                for key in writer.fieldnames or []
            })
    _write_index(out_dir, rows)

    bad = [row for row in rows if row["status"] != "pass"]
    print(
        "numscope fp32 complete: "
        f"{len(rows) - len(bad)}/{len(rows)} ops pass; "
        f"status_counts={summary['status_counts']}; out={out_dir}",
        flush=True,
    )
    return 1 if bad and args.fail_on_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
