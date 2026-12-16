"""Declarative helpers for ATen registry entries.

The registry is the trusted problem definition. It owns shapes, legal value
domains, expected ATen behavior, and the reference launch plan. Candidate JSON
/ MCP submit_plan payloads are exported from this data instead of maintained as
a second source of truth.
"""
from __future__ import annotations

import builtins
from collections.abc import Mapping
import json
import keyword
import re
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import torch

from kernelbox.safe_eval import safe_eval, safe_eval_int
from kernelbox.test_inputs import (
    adversarial_pair,
    adversarial_unit,
    seeded_randn,
    special_values,
)


Shape = tuple[int | str, ...]


@dataclass(frozen=True)
class DimRule:
    kind: str
    value: int
    perf: bool = False


@dataclass(frozen=True)
class DimSpec:
    default: int
    min: int | None = None
    max: int | None = None
    perf_min: int | None = None
    perf_max: int | None = None
    values: tuple[int, ...] | None = None
    perf_values: tuple[int, ...] | None = None
    multiple_of: tuple[int, ...] = ()
    perf_multiple_of: tuple[int, ...] = ()
    power_of: tuple[int, ...] = ()
    perf_power_of: tuple[int, ...] = ()
    implicit: bool = False


DimLike = int | DimSpec


@dataclass(frozen=True)
class Constraint:
    expr: str


@dataclass(frozen=True)
class ValueSpec:
    kind: str = "any"
    finite: bool | None = None
    no_nan: bool | None = None
    min: int | float | None = None
    max: int | float | None = None
    amin: int | float | None = None
    amax: int | float | None = None
    index_low: int | str | None = None
    index_high: int | str | None = None
    params: tuple[Any, ...] = ()


ANY = ValueSpec()


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: str = "float32"
    shape: Shape = ("n",)
    legal: ValueSpec = ANY
    perf: ValueSpec | None = None
    stable: ValueSpec | None = None


TensorLike = TensorSpec | str


@dataclass(frozen=True)
class OutputSpec:
    name: str
    dtype: str = "float32"
    shape: Shape = ("n",)


@dataclass(frozen=True)
class PtrParam:
    kind: str
    target: int | str = 0


@dataclass(frozen=True)
class ScalarParam:
    dtype: str
    value: int | float | bool | str
    legal: ValueSpec = ANY
    perf: ValueSpec | None = None


@dataclass(frozen=True)
class LaunchSpec:
    params: tuple[Any, ...]
    threads: Any = None
    block: Any = 256
    grid: Any = None
    kernel: int = 0
    smem: Any = None
    clear_outputs: bool | None = None
    sync: bool | None = None
    constants: dict[str, int | float] | None = None
    vars: dict[str, int | float | str] | None = None
    auto: bool = False

    def to_step(
        self,
        inputs: tuple[TensorSpec, ...],
        outputs: tuple[OutputSpec, ...],
        dims: dict[str, int] | None = None,
        derived: dict[str, int | float | str] | None = None,
        *,
        kernel: int | None = None,
        when: str | int | float | bool | None = None,
        step_vars: dict[str, int | float | str | bool] | None = None,
        path_name: str | None = None,
    ) -> dict[str, Any]:
        """Lower this launch spec into one concrete plan step."""
        if self.grid is not None and self.threads is not None:
            raise ValueError("launch accepts either grid or threads, not both")
        in_names = {spec.name: i for i, spec in enumerate(inputs)}
        out_names = {spec.name: i for i, spec in enumerate(outputs)}
        if self.auto:
            params = _auto_launch_params(inputs, outputs, dims, self.params)
        else:
            params = self.params
        step: dict[str, Any] = {
            "kernel": self.kernel if kernel is None else int(kernel),
            "block": self.block,
            "params": [
                _param_to_json(param, in_names, out_names)
                for param in params
            ],
        }
        if path_name:
            step["path"] = str(path_name)
        if when is not None and when is not True:
            step["when"] = when
        if step_vars:
            step["vars"] = dict(step_vars)
        if self.threads is None and self.grid is None:
            step["threads"] = "n"
        elif self.threads is not None:
            step["threads"] = self.threads
        else:
            step["grid"] = self.grid
        if self.smem is not None:
            step["smem"] = self.smem
        if self.clear_outputs is not None:
            step["clear_outputs"] = bool(self.clear_outputs)
        if self.sync is not None:
            step["sync"] = bool(self.sync)
        return step

    def to_plan(
        self,
        inputs: tuple[TensorSpec, ...],
        outputs: tuple[OutputSpec, ...],
        dims: dict[str, int] | None = None,
        derived: dict[str, int | float | str] | None = None,
    ) -> dict[str, Any]:
        step = self.to_step(inputs, outputs, dims, derived)
        plan: dict[str, Any] = {"steps": [step]}
        if self.constants:
            plan["constants"] = dict(self.constants)
        if self.vars or derived:
            plan["vars"] = {**dict(derived or {}), **dict(self.vars or {})}
        return plan


@dataclass(frozen=True)
class PathSpec:
    """One dimension-specialized implementation path.

    A path is the author-facing unit for fast/slow dispatch: one source, one
    launch spec, one optional predicate, and optional compile-time defines.
    Registry export lowers paths into the existing kernel_source/defines/steps
    payload shape consumed by KernelBox.
    """
    name: str
    source: str
    launch: LaunchSpec | dict[str, Any]
    when: str | int | float | bool | None = None
    defines: dict[str, int | float | bool | str | "DefineLiteral"] | None = None
    otherwise: bool = False


@dataclass(frozen=True)
class DefineLiteral:
    value: int | float | bool | str


class TensorArgs(SimpleNamespace):
    """Named tensor view passed to registry expected() callbacks."""

    def __init__(self, names: tuple[str, ...], values: list[torch.Tensor]):
        super().__init__(**dict(zip(names, values)))
        self._names = names
        self._values = values

    def __getitem__(self, key: int | str) -> torch.Tensor:
        if isinstance(key, str):
            return getattr(self, key)
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)


def multiple_of(value: int) -> DimRule:
    return DimRule("multiple_of", int(value))


def perf_multiple_of(value: int) -> DimRule:
    return DimRule("multiple_of", int(value), perf=True)


def power_of(value: int = 2) -> DimRule:
    return DimRule("power_of", int(value))


def perf_power_of(value: int = 2) -> DimRule:
    return DimRule("power_of", int(value), perf=True)


def dim(
    default: int,
    *rules: DimRule,
    min: int | None = None,
    max: int | None = None,
    perf_min: int | None = None,
    perf_max: int | None = None,
    values: list[int] | tuple[int, ...] | None = None,
    perf_values: list[int] | tuple[int, ...] | None = None,
) -> DimSpec:
    """Declare a fuzzable dimension.

    Hard constraints apply to every correctness run. ``perf_*`` constraints
    apply only when a runner selects the performance regime.
    """
    hard_mult = []
    perf_mult = []
    hard_pow = []
    perf_pow = []
    for rule in rules:
        if not isinstance(rule, DimRule):
            raise TypeError(f"dim() rules must be DimRule objects, got {rule!r}")
        if rule.kind == "multiple_of":
            (perf_mult if rule.perf else hard_mult).append(rule.value)
        elif rule.kind == "power_of":
            (perf_pow if rule.perf else hard_pow).append(rule.value)
        else:
            raise ValueError(f"unknown dim rule {rule.kind!r}")
    if max is not None and perf_max is not None and max == perf_max:
        perf_max = None
    if max is not None and perf_max is not None and max < perf_max:
        raise ValueError("dim max must be >= perf_max")
    if min is not None and perf_min is not None and min > perf_min:
        raise ValueError("dim min must be <= perf_min")
    if min is not None and max is not None and min > max:
        raise ValueError("dim min must be <= max")
    if max is not None and perf_min is not None and max < perf_min:
        raise ValueError("dim max must be >= perf_min")
    if min is not None and perf_max is not None and min > perf_max:
        raise ValueError("dim min must be <= perf_max")
    if perf_min is not None and perf_max is not None and perf_min > perf_max:
        raise ValueError("dim perf_min must be <= perf_max")
    spec = DimSpec(
        default=int(default),
        min=None if min is None else int(min),
        max=None if max is None else int(max),
        perf_min=None if perf_min is None else int(perf_min),
        perf_max=None if perf_max is None else int(perf_max),
        values=None if values is None else tuple(int(v) for v in values),
        perf_values=None if perf_values is None else tuple(int(v) for v in perf_values),
        multiple_of=tuple(hard_mult),
        perf_multiple_of=tuple(perf_mult),
        power_of=tuple(hard_pow),
        perf_power_of=tuple(perf_pow),
    )
    _validate_dim_spec(spec)
    return spec


def fixed(value: int) -> DimSpec:
    """Dimension or integer parameter fixed for all generated shape cases."""
    return dim(value, values=(int(value),), perf_values=(int(value),))


def choices(default: int, *values: int) -> DimSpec:
    """Small finite legal set for integer hyperparameters."""
    all_values = []
    for value in (int(default), *(int(v) for v in values)):
        if value not in all_values:
            all_values.append(value)
    return dim(default, values=tuple(all_values), perf_values=(int(default),))


def size(default: int, *,
         min: int = 1,
         max: int | None = None,
         perf_min: int | None = None,
         perf_max: int | None = None,
         multiple: int | None = None,
         perf_multiple: int | None = 16,
         values: list[int] | tuple[int, ...] | None = None,
         perf_values: list[int] | tuple[int, ...] | None = None) -> DimSpec:
    """Concise fuzzable tensor-extent spec.

    ``dim(...)`` remains the fully explicit primitive. ``size(...)`` is the
    common registry shorthand for tensor extents: legal starts at 1 and is
    otherwise unbounded unless the op declares a hard maximum. Debug/perf
    runners choose finite samples; they do not define the legal domain.
    """
    rules: list[DimRule] = []
    if multiple is not None:
        rules.append(multiple_of(multiple))
    if perf_multiple is not None:
        rules.append(perf_multiple_of(perf_multiple))
    return dim(
        default,
        *rules,
        min=min,
        max=max,
        perf_min=perf_min,
        perf_max=perf_max,
        values=values,
        perf_values=perf_values,
    )


def c(expr: str) -> Constraint:
    """Arbitrary safe integer predicate over registry dimension names."""
    return Constraint(str(expr))


def divides(divisor: str, value: str) -> Constraint:
    return c(f"({value}) % ({divisor}) == 0")


def le(left: str, right: str) -> Constraint:
    return c(f"({left}) <= ({right})")


def lt(left: str, right: str) -> Constraint:
    return c(f"({left}) < ({right})")


def ge(left: str, right: str) -> Constraint:
    return c(f"({left}) >= ({right})")


def eq(left: str, right: str) -> Constraint:
    return c(f"({left}) == ({right})")


def finite(*, min: int | float | None = None,
           max: int | float | None = None,
           amin: int | float | None = None,
           amax: int | float | None = None) -> ValueSpec:
    return ValueSpec("finite", finite=True, min=min, max=max, amin=amin, amax=amax)


def notnan(*, min: int | float | None = None,
           max: int | float | None = None,
           amin: int | float | None = None,
           amax: int | float | None = None) -> ValueSpec:
    """Value domain that excludes NaN while preserving legal infinities."""
    return ValueSpec("notnan", no_nan=True, min=min, max=max, amin=amin, amax=amax)


def stable(*, min: int | float | None = None,
           max: int | float | None = None,
           amin: int | float | None = None,
           amax: int | float | None = 100_000.0) -> ValueSpec:
    """Numerically stable generated-value envelope, separate from legality.

    This is intentionally opt-in. It is for ops where huge legal values make
    reduction/roundoff validation meaningless due catastrophic cancellation.
    Elementwise ops should usually keep the default unrestricted sentinels.
    """
    return ValueSpec("stable", min=min, max=max, amin=amin, amax=amax)


def bounded(lo: int | float, hi: int | float, *,
            finite: bool = True) -> ValueSpec:
    return ValueSpec("bounded", finite=finite, min=lo, max=hi)


def index(*args: int | str) -> ValueSpec:
    """Integer index domain. ``index("C")`` means ``[0, C)``."""
    if len(args) == 1:
        low: int | str = 0
        high = args[0]
    elif len(args) == 2:
        low, high = args
    else:
        raise TypeError("index() expects upper or lower, upper")
    return ValueSpec("index", finite=True, index_low=low, index_high=high)


def unique_index(*args: int | str) -> ValueSpec:
    """Index domain with unique values along each row's last axis.

    This is required for scatter-without-reduction: duplicate indices are
    accepted by PyTorch but the selected writer is not a stable mathematical
    function, so exact hidden validation should not depend on that race.
    """
    spec = index(*args)
    return ValueSpec("unique_index", finite=True,
                     index_low=spec.index_low, index_high=spec.index_high)


def offsets(*args: int | str) -> ValueSpec:
    """Sorted integer offsets in ``[low, high)`` for segment-style ops."""
    spec = index(*args)
    return ValueSpec("offsets", finite=True,
                     index_low=spec.index_low, index_high=spec.index_high)


def window_indices(
    spatial: int | str | Sequence[int | str],
    kernel: int | str | Sequence[int | str],
    *,
    stride: int | str | Sequence[int | str] | None = None,
    padding: int | str | Sequence[int | str] = 0,
) -> ValueSpec:
    """Flattened input-spatial indices valid for each output window.

    The tensor shape supplies the output-window coordinates via its trailing
    dimensions. ``spatial`` supplies the input spatial extents; ``kernel``,
    ``stride`` and ``padding`` use the usual pooling/convolution convention.
    The generated values are flattened over only the input spatial dimensions,
    matching operators that store per-channel/per-sample window indices.
    """
    spatial_t = _value_tuple(spatial)
    kernel_t = _value_tuple(kernel)
    if not spatial_t:
        raise ValueError("window_indices spatial rank must be >= 1")
    rank = len(spatial_t)
    if len(kernel_t) != rank:
        raise ValueError("window_indices kernel rank must match spatial rank")
    stride_t = kernel_t if stride is None else _broadcast_value_tuple(stride, rank)
    padding_t = _broadcast_value_tuple(padding, rank)
    return ValueSpec(
        "window_indices",
        finite=True,
        params=(spatial_t, kernel_t, stride_t, padding_t),
    )


def bool_values() -> ValueSpec:
    return ValueSpec("bool")


def f32(name: str, shape: Shape | str | int | None = None, *,
        legal: ValueSpec | None = None,
        perf: ValueSpec | None = None,
        stable: ValueSpec | None = None) -> TensorSpec:
    return TensorSpec(name=name, dtype="float32",
                      shape=_shape_tuple(shape), legal=legal or ANY,
                      perf=perf, stable=stable)


def i64(name: str, shape: Shape | str | int | None = None, *,
        legal: ValueSpec | None = None,
        perf: ValueSpec | None = None) -> TensorSpec:
    return TensorSpec(name=name, dtype="int64",
                      shape=_shape_tuple(shape), legal=legal or ANY,
                      perf=perf)


def bool_(name: str, shape: Shape | str | int | None = None, *,
          legal: ValueSpec | None = None,
          perf: ValueSpec | None = None) -> TensorSpec:
    return TensorSpec(name=name, dtype="bool",
                      shape=_shape_tuple(shape), legal=legal or bool_values(),
                      perf=perf)


def f32_pos(name: str, shape: Shape | str | int | None = None) -> TensorSpec:
    return f32(name, shape, legal=finite(min=0.0))


def f32_unit(name: str, shape: Shape | str | int | None = None) -> TensorSpec:
    return f32(name, shape, legal=bounded(-0.99, 0.99))


def f32_out(name: str = "out0",
            shape: Shape | str | int | None = None) -> OutputSpec:
    return OutputSpec(name=name, dtype="float32", shape=_shape_tuple(shape))


def i64_out(name: str = "out0",
            shape: Shape | str | int | None = None) -> OutputSpec:
    return OutputSpec(name=name, dtype="int64", shape=_shape_tuple(shape))


def i32_out(name: str = "out0",
            shape: Shape | str | int | None = None) -> OutputSpec:
    return OutputSpec(name=name, dtype="int32", shape=_shape_tuple(shape))


def bool_out(name: str = "out0",
             shape: Shape | str | int | None = None) -> OutputSpec:
    return OutputSpec(name=name, dtype="bool", shape=_shape_tuple(shape))


def out(target: int | str = 0) -> PtrParam:
    return PtrParam("output", target)


def scalar(dtype: str, value: int | float | bool | str, *,
           legal: ValueSpec | None = None,
           perf: ValueSpec | None = None) -> ScalarParam:
    return ScalarParam(dtype, value, legal or ANY, perf)


def u32(value: int | str) -> ScalarParam:
    return scalar("uint32", value)


def i32(value: int | str) -> ScalarParam:
    return scalar("int32", value)


def f32_scalar(value: float | str) -> ScalarParam:
    return scalar("float32", value)


def launch(*args: Any, params: list[Any] | tuple[Any, ...] | None = None,
           threads: Any = None, block: Any = 256, grid: Any = None,
           kernel: int = 0, smem: Any = None,
           clear_outputs: bool | None = None,
           sync: bool | None = None,
           constants: dict[str, int | float] | None = None,
           vars: dict[str, int | float | str] | None = None) -> LaunchSpec:
    """Fully explicit launch plan. Parameter order is exactly as listed."""
    all_params = tuple(args) + tuple(params or ())
    return LaunchSpec(
        params=all_params,
        threads=threads,
        block=block,
        grid=grid,
        kernel=kernel,
        smem=smem,
        clear_outputs=clear_outputs,
        sync=sync,
        constants=constants,
        vars=vars,
        auto=False,
    )


def launch_auto(*extras: Any,
                threads: Any = None, block: Any = 256, grid: Any = None,
                kernel: int = 0, smem: Any = None,
                clear_outputs: bool | None = None,
                sync: bool | None = None,
                constants: dict[str, int | float] | None = None,
                vars: dict[str, int | float | str] | None = None) -> LaunchSpec:
    """Implicit launch: inputs, outputs, extras, then base dims."""
    return LaunchSpec(
        params=tuple(extras),
        threads=threads,
        block=block,
        grid=grid,
        kernel=kernel,
        smem=smem,
        clear_outputs=clear_outputs,
        sync=sync,
        constants=constants,
        vars=vars,
        auto=True,
    )


def define_literal(value: int | float | bool | str) -> DefineLiteral:
    """Use a literal C preprocessor value instead of a safe-eval expression."""
    return DefineLiteral(value)


def path(name: str, source: str, *,
         launch: LaunchSpec | None = None,
         plan: dict[str, Any] | None = None,
         when: str | int | float | bool | None = None,
         defines: dict[str, int | float | bool | str | DefineLiteral] | None = None,
         otherwise: bool = False) -> PathSpec:
    """Declare one implementation path for shape/dimension dispatch.

    ``when`` is evaluated with the same safe expression context as launch
    plans. ``defines`` may be static values or safe expressions; expression
    values are expanded into finite compile variants by registry export.
    """
    if not isinstance(source, str):
        raise TypeError("path source must be a CUDA source string")
    if launch is not None and plan is not None:
        raise ValueError("path accepts launch= or plan=, not both")
    launch_or_plan: LaunchSpec | dict[str, Any] = launch or plan or launch_auto()
    return PathSpec(
        name=str(name),
        source=source,
        launch=launch_or_plan,
        when=when,
        defines=None if defines is None else dict(defines),
        otherwise=bool(otherwise),
    )


def round_up(value: int, tile: int) -> int:
    """Number of ``tile`` chunks covering value."""
    return (int(value) + int(tile) - 1) // int(tile)


def round_dim(name: str, tile: int) -> Callable[[dict[str, int]], int]:
    return lambda dims: round_up(dims[name], tile)


def runtime_dims_from_inputs(
    tensors: tuple[TensorSpec, ...] | list[TensorSpec] | None,
    inputs: list[torch.Tensor] | tuple[torch.Tensor, ...],
    default_dims: dict[str, int],
    derived: dict[str, int | float | str] | None = None,
    *,
    include_defaults: bool = True,
    include_derived: bool = True,
) -> dict[str, int | float]:
    """Resolve launch dimensions from actual runtime tensor shapes."""
    return dims_from_inputs(
        tuple(tensors or ()),
        list(inputs),
        dict(default_dims),
        dict(derived or {}),
        include_defaults=include_defaults,
        include_derived=include_derived,
    )


def dims_with_derived(
    dims: dict[str, int | float],
    derived: dict[str, int | float | str] | None = None,
) -> dict[str, int | float]:
    """Resolve derived dimension expressions from an explicit dim map."""
    return _with_derived(dict(dims), dict(derived or {}))


def shape_cases(
    default_dims: dict[str, int],
    dim_specs: dict[str, DimSpec] | None = None,
    *,
    derived: dict[str, int | float | str] | None = None,
    regime: str = "debug",
    constraints: Sequence[str] | None = None,
    case_size_exprs: Sequence[str] | None = None,
    max_case_elements: int = 2_000_000,
) -> list[tuple[int, ...]]:
    """Return ordered shape tuples for the generated hidden task.

    Every registry dimension is fuzzable by default. A bare integer in
    ``dims={...}`` is only the default value; use ``fixed(...)`` for true
    constants and ``dim(...)/size(...)`` plus ``constraints=[...]`` for explicit
    legal domains. ``perf`` applies perf-only constraints to produce benchmark
    shapes.
    """
    if regime not in ("debug", "legal", "perf"):
        raise ValueError(f"unknown shape regime {regime!r}")
    defaults = {str(k): int(v) for k, v in default_dims.items()}
    specs = dim_specs or {}
    derived = dict(derived or {})
    constraints = tuple(_constraint_expr(item) for item in (constraints or ()))
    case_size_exprs = tuple(str(expr) for expr in (case_size_exprs or ()))
    keys = list(defaults)
    if regime == "perf":
        dims = {
            key: _perf_dim_value(key, default, specs.get(key))
            for key, default in defaults.items()
        }
        shape = tuple(dims[key] for key in keys)
        if constraints and not _shape_satisfies_constraints(keys, shape, constraints, derived):
            shape = tuple(defaults[key] for key in keys)
        return [shape]

    base = tuple(defaults[key] for key in keys)
    per_dim_values = {
        key: _debug_dim_values(default, specs.get(key))
        for key, default in defaults.items()
    }
    shapes: list[tuple[int, ...]] = []
    seen_shapes: set[tuple[int, ...]] = set()

    def add(
        shape: tuple[int, ...],
        *,
        required: bool = False,
        element_limit: int = max_case_elements,
    ) -> None:
        if shape in seen_shapes:
            return
        ctx = None
        if constraints or (not required and case_size_exprs):
            try:
                ctx = _shape_context(keys, shape, derived)
            except Exception:
                if constraints:
                    return
        if constraints and not _shape_satisfies_constraints(
                keys, shape, constraints, derived, ctx=ctx):
            return
        if (
            not required
            and _case_element_count(keys, shape, derived, case_size_exprs, ctx=ctx)
            > element_limit
        ):
            return
        seen_shapes.add(shape)
        shapes.append(shape)

    add(base, required=True)
    if any(len(per_dim_values[key]) > 1 for key in keys):
        low = tuple(per_dim_values[key][1] if len(per_dim_values[key]) > 1
                    else defaults[key] for key in keys)
        high = tuple(per_dim_values[key][-1] for key in keys)
        add(low)
        add(high)
    large_shape = _large_debug_dim_case(
        keys, defaults, specs, derived, case_size_exprs)
    if large_shape is not None:
        add(large_shape, element_limit=min(16_000_000, max_case_elements))
    max_values = max((len(per_dim_values[key]) for key in keys), default=1)
    for value_index in range(1, max_values):
        for axis, key in enumerate(keys):
            values = per_dim_values[key]
            if value_index >= len(values):
                continue
            shape = list(base)
            shape[axis] = values[value_index]
            add(tuple(shape))
    return shapes[:24]


def _large_debug_dim_case(
    keys: list[str],
    defaults: dict[str, int],
    specs: dict[str, DimSpec],
    derived: dict[str, int | float | str],
    case_size_exprs: Sequence[str],
) -> tuple[int, ...] | None:
    """One deterministic large 1D/2D case for debug validation.

    The sum of tensor/output products is kept in [1M, 16M] and every selected
    dimension starts as a multiple of 64. Hard DimSpec constraints still win;
    if they cannot preserve the requested range, no large case is emitted.
    """
    if len(keys) not in (1, 2):
        return None
    products = (1_048_576, 2_097_152, 4_194_304, 8_388_608, 16_777_216)
    salt = sum(
        (i + 1) * (int(defaults[key]) + 17 * len(key))
        for i, key in enumerate(keys)
    )
    sides = (512, 640, 768, 1024, 1280, 1536, 2048, 3072, 4096)
    raw_shapes = []
    for i, product in enumerate(products):
        if len(keys) == 1:
            raw_shapes.append((product,))
        else:
            first = sides[((salt // 7) + i) % len(sides)]
            second = max(64, round_up(product // first, 64) * 64)
            raw_shapes.append((first, second))

    for raw_shape in raw_shapes:
        coerced = []
        for key, raw in zip(keys, raw_shape):
            spec = specs.get(key)
            value = int(raw)
            if spec is not None:
                maybe = _coerce_debug_dim_value(value, spec)
                if maybe is None:
                    break
                value = int(maybe)
            if value % 64 != 0:
                break
            coerced.append(value)
        if len(coerced) != len(keys):
            continue
        shape = tuple(coerced)
        total = _case_element_count(keys, shape, derived, case_size_exprs)
        if 1_048_576 <= total <= 16_777_216:
            return shape
    return None


def _dim_product(shape: tuple[int, ...]) -> int:
    total = 1
    for value in shape:
        total *= max(1, int(value))
    return total


def _debug_dim_values(default: int, spec: DimSpec | None) -> list[int]:
    default = int(default)
    if spec is None:
        return [default]
    candidates = [default]
    if spec.values:
        candidates.extend(int(value) for value in spec.values)
    else:
        candidates.extend([1, 2, 3, 4, 7, 8, 16, 31, 32, 64, 127, 128])
        if spec.min is not None:
            candidates.append(int(spec.min))
        if spec.perf_min is not None:
            candidates.append(int(spec.perf_min))
        if default > 1:
            candidates.append(max(1, default // 2))
        candidates.append(default * 2)
    if spec.perf_values:
        candidates.extend(int(value) for value in spec.perf_values)
    try:
        candidates.append(_perf_dim_value("_debug", default, spec))
    except ValueError:
        pass

    out: list[int] = []
    for raw in candidates:
        value = _coerce_debug_dim_value(int(raw), spec)
        if value is None:
            continue
        # Debug shape fuzzing should find shape bugs without accidentally
        # turning every deep validation into a giant performance run.
        if value > 2048 and value != default:
            continue
        if value not in out:
            out.append(value)
    return out or [default]


def _shape_satisfies_constraints(
    keys: list[str],
    shape: tuple[int, ...],
    constraints: Sequence[str],
    derived: dict[str, int | float | str] | None = None,
    *,
    ctx: dict[str, int | float] | None = None,
) -> bool:
    if ctx is None:
        try:
            ctx = _shape_context(keys, shape, derived)
        except Exception:
            return False
    for expr in constraints:
        try:
            if not bool(safe_eval(expr, ctx)):
                return False
        except Exception:
            return False
    return True


def _case_element_count(
    keys: list[str],
    shape: tuple[int, ...],
    derived: dict[str, int | float | str] | None,
    size_exprs: Sequence[str],
    *,
    ctx: dict[str, int | float] | None = None,
) -> int:
    if not size_exprs:
        return _dim_product(shape)
    if ctx is None:
        ctx = _shape_context(keys, shape, derived)
    total = 0
    try:
        for expr in size_exprs:
            if _is_plain_name(expr, ctx):
                total += max(1, int(ctx[expr]))
            else:
                total += max(1, int(safe_eval(expr, ctx)))
    except Exception:
        return _dim_product(shape)
    return total


def _is_plain_name(expr: Any, names) -> bool:
    """Whether ``safe_eval(expr, names)`` is exactly ``names[expr]``, so the parse can be skipped: ``expr`` is an
    ASCII name found in ``names`` whose value is no tuple. Everything else goes to safe_eval, which answers
    otherwise: True, False and None parse as constants and other keywords do not parse, a non-ASCII name is
    normalized by the parser before the lookup, a bare tuple is refused, and so is an over-long expression."""
    if not (isinstance(expr, str) and expr.isascii() and expr.isidentifier() and not keyword.iskeyword(expr)
            and len(expr) <= 512 and expr in names):
        return False
    # a plain dict is the usual context, so it is told first, without the slower check for any mapping
    return not ((type(names) is dict or isinstance(names, Mapping)) and isinstance(names[expr], tuple))


def _shape_context(
    keys: list[str],
    shape: tuple[int, ...],
    derived: dict[str, int | float | str] | None = None,
) -> dict[str, int | float]:
    ctx: dict[str, int | float] = {
        key: int(value) for key, value in zip(keys, shape)
    }
    for key, value in (derived or {}).items():
        if isinstance(value, (int, float)):
            ctx[str(key)] = value
        else:
            expr = str(value)
            ctx[str(key)] = ctx[expr] if _is_plain_name(expr, ctx) else safe_eval(expr, ctx)
    return ctx


def _constraint_expr(value: str | Constraint) -> str:
    if isinstance(value, Constraint):
        return value.expr
    return str(value)


def _coerce_debug_dim_value(value: int, spec: DimSpec) -> int | None:
    value = int(value)
    if spec.min is not None:
        value = max(value, int(spec.min))
    if spec.max is not None:
        value = min(value, int(spec.max))
    for divisor in spec.multiple_of:
        value = _ceil_to_multiple(value, divisor)
    for base in spec.power_of:
        value = _next_power(value, base)
    if _dim_value_ok(spec, value, perf=False):
        return value
    return None


def _expr_true(value: str | int | float | bool | None) -> str:
    if value is None or value is True:
        return "1"
    if value is False:
        return "0"
    return str(value)


def _and_expr(*parts: str) -> str:
    real = [part for part in parts if part and part != "1"]
    if not real:
        return "1"
    if any(part == "0" for part in real):
        return "0"
    return " and ".join(f"({part})" for part in real)


def _not_expr(expr: str) -> str:
    if not expr or expr == "0":
        return "1"
    if expr == "1":
        return "0"
    return f"not ({expr})"


def _eq_expr(expr: str, value: int | float | bool) -> str:
    if isinstance(value, bool):
        rhs = "1" if value else "0"
    elif isinstance(value, float):
        rhs = repr(float(value))
    else:
        rhs = str(int(value))
    return f"({expr}) == ({rhs})"


def _define_value(value: int | float | bool | str | DefineLiteral,
                  ctx: dict[str, int | float]) -> int | float | bool | str:
    if isinstance(value, DefineLiteral):
        return value.value
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    result = safe_eval(str(value), ctx)
    if isinstance(result, tuple):
        raise ValueError(f"define expression {value!r} resolved to tuple")
    if isinstance(result, bool):
        return int(result)
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return result


def _define_values(
    defines: dict[str, int | float | bool | str | DefineLiteral] | None,
    ctx: dict[str, int | float],
) -> dict[str, int | float | bool | str] | None:
    if not defines:
        return None
    return {
        str(key): _define_value(value, ctx)
        for key, value in defines.items()
    }


def _defines_have_expr(
    defines: dict[str, int | float | bool | str | DefineLiteral] | None,
) -> bool:
    return any(isinstance(value, str) for value in (defines or {}).values())


def _defines_key(defines: dict[str, int | float | bool | str] | None) -> str:
    return json.dumps(defines or {}, sort_keys=True, separators=(",", ":"))


def _compile_shapes_for_entry(
    default_dims: dict[str, int],
    dim_specs: dict[str, DimSpec],
    derived: dict[str, int | float | str],
    constraints: Sequence[str],
    case_size_exprs: Sequence[str],
    max_case_elements: int,
    validation_overrides: dict[str, Any] | None = None,
) -> list[tuple[int, ...]]:
    """The shapes an entry's compile contexts are built for: its fuzz and bench shapes and its cases' shapes.

    Every entry computes them when it registers, because generating them can refuse a mis-specified entry, as it
    always did: a derived value that cannot be computed at a shape whose size is counted, or a dim spec with no
    perf value."""
    validation_overrides = validation_overrides or {}
    shapes: list[tuple[int, ...]] = []
    for key, regime in (("fuzz_shapes", "debug"), ("bench_shapes", "perf")):
        override = validation_overrides.get(key)
        if override is not None:
            source_shapes = [
                tuple(int(value) for value in shape)
                for shape in override
            ]
        else:
            source_shapes = shape_cases(
                default_dims, dim_specs, derived=derived, regime=regime,
                constraints=constraints, case_size_exprs=case_size_exprs,
                max_case_elements=max_case_elements)
        for shape in source_shapes:
            if shape not in shapes:
                shapes.append(shape)
    for case in validation_overrides.get("cases") or ():
        if isinstance(case, dict) and isinstance(case.get("shape"), (list, tuple)):
            shape = tuple(int(value) for value in case["shape"])
            if shape not in shapes:
                shapes.append(shape)
    return shapes


def _compile_contexts_for_entry(
    shapes: Sequence[tuple[int, ...]],
    default_dims: dict[str, int],
    derived: dict[str, int | float | str],
    tensors: tuple[TensorSpec, ...],
    outputs: tuple[OutputSpec, ...],
) -> list[dict[str, int | float]]:
    """One context for each of ``shapes`` (_compile_shapes_for_entry) at which the entry's derived values and its
    tensor and output shapes can be computed, or the context of the default dims when there is none."""
    keys = list(default_dims)
    contexts = []
    for shape in shapes:
        try:
            ctx = _shape_context(keys, shape, derived)
            tensor_shapes = tuple(_resolve_shape(spec.shape, ctx)
                                  for spec in tensors)
            output_shapes = tuple(_resolve_shape(spec.shape, ctx)
                                  for spec in outputs)
            elements = tuple(_dim_product(item) for item in tensor_shapes)
            ctx["shapes"] = tensor_shapes
            ctx["elements"] = elements
            if elements and "n" not in ctx:
                ctx["n"] = elements[0]
            if tensor_shapes:
                first = tensor_shapes[0]
                ctx.setdefault("rows", first[0] if len(first) >= 1 else 1)
                ctx.setdefault("cols", first[1] if len(first) >= 2 else 1)
                ctx.setdefault("ndim", len(first))
            ctx["output_shapes"] = output_shapes
            contexts.append(ctx)
        except Exception:
            continue
    if not contexts:
        ctx = _shape_context(keys, tuple(default_dims[key] for key in keys), derived)
        contexts.append(ctx)
    return contexts


def _lower_paths(
    paths: Sequence[PathSpec],
    inputs: tuple[TensorSpec, ...],
    outputs: tuple[OutputSpec, ...],
    default_dims: dict[str, int],
    derived: dict[str, int | float | str],
    *,
    dim_specs: dict[str, DimSpec],
    constraints: Sequence[str],
    case_size_exprs: Sequence[str],
    max_case_elements: int,
    validation_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Every entry generates its shapes here, as it always did, and that is what refuses a mis-specified entry. The
    # contexts of those shapes are read only by a path with expression defines, so they are built for the first
    # such path, and an entry with none skips them. The one refusal that building them gave is kept: when the
    # context of the entry's own default dims cannot be computed, they are built here after all, which raises
    # when no shape gives a context.
    compile_shapes = _compile_shapes_for_entry(
        default_dims, dim_specs, derived, constraints, case_size_exprs, max_case_elements, validation_overrides)
    try:
        _shape_context(list(default_dims), tuple(default_dims[key] for key in default_dims), derived)
        default_dims_fail = False
    except Exception:
        default_dims_fail = True
    compile_contexts: list[dict[str, int | float]] | None = None
    if default_dims_fail:        # outside the except, so that a refusal is raised once and not as its own context
        compile_contexts = _compile_contexts_for_entry(compile_shapes, default_dims, derived, inputs, outputs)
    sources: list[str] = []
    defines_list: list[dict[str, int | float | bool | str] | None] = []
    steps: list[dict[str, Any]] = []
    kernel_by_key: dict[tuple[str, str], int] = {}
    plan_constants: dict[str, int | float] = {}
    plan_vars: dict[str, int | float | str] = dict(derived)
    prior_raw_whens: list[str] = []

    def kernel_index(source: str, defines: dict[str, Any] | None) -> int:
        key = (source, _defines_key(defines))
        existing = kernel_by_key.get(key)
        if existing is not None:
            return existing
        idx = len(sources)
        kernel_by_key[key] = idx
        sources.append(source)
        defines_list.append(None if not defines else dict(defines))
        return idx

    def merge_plan_bits(spec: LaunchSpec | dict[str, Any]) -> None:
        if isinstance(spec, LaunchSpec):
            constants = spec.constants or {}
            variables = spec.vars or {}
        elif isinstance(spec, dict):
            constants = spec.get("constants") or {}
            variables = spec.get("vars") or {}
        else:
            raise TypeError(
                f"path launch must be LaunchSpec or plan dict, got {spec!r}")
        for key, value in constants.items():
            if key in plan_constants and plan_constants[key] != value:
                raise ValueError(f"conflicting path launch constant {key!r}")
            plan_constants[str(key)] = value
        for key, value in variables.items():
            if key in plan_vars and plan_vars[key] != value:
                raise ValueError(f"conflicting path launch var {key!r}")
            plan_vars[str(key)] = value

    def emit_steps(
        launch_spec: LaunchSpec | dict[str, Any],
        *,
        kernel: int,
        when: str,
        step_vars: dict[str, int | float | bool | str] | None,
        path_name: str,
    ) -> list[dict[str, Any]]:
        numeric_step_vars = {
            str(k): v for k, v in (step_vars or {}).items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        if isinstance(launch_spec, LaunchSpec):
            return [launch_spec.to_step(
                inputs, outputs, default_dims, derived,
                kernel=kernel, when=when,
                step_vars=numeric_step_vars or None,
                path_name=path_name)]
        if not isinstance(launch_spec, dict):
            raise TypeError(
                f"path launch must be LaunchSpec or plan dict, got {launch_spec!r}")
        raw_steps = launch_spec.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            raise ValueError("path plan= requires a non-empty steps list")
        out_steps: list[dict[str, Any]] = []
        for raw in raw_steps:
            if not isinstance(raw, dict):
                raise ValueError("path plan= steps must be dicts")
            raw_kernel = raw.get("kernel", 0)
            if raw_kernel != 0:
                raise ValueError(
                    "path plan= currently supports one path source; "
                    "every step kernel must be 0")
            step = dict(raw)
            step["kernel"] = kernel
            step["path"] = path_name
            step["when"] = _and_expr(when, _expr_true(step.get("when")))
            if numeric_step_vars:
                existing_vars = dict(step.get("vars") or {})
                overlap = set(existing_vars) & set(numeric_step_vars)
                if overlap:
                    raise ValueError(
                        f"path step vars collide with defines: {sorted(overlap)}")
                step["vars"] = {**existing_vars, **numeric_step_vars}
            out_steps.append(step)
        return out_steps

    for spec in paths:
        if not isinstance(spec, PathSpec):
            raise TypeError(f"paths must contain PathSpec values, got {spec!r}")
        raw_when = _expr_true(spec.when)
        if spec.otherwise:
            shadow = " or ".join(f"({item})" for item in prior_raw_whens)
            effective_when = _not_expr(shadow or "0")
        else:
            shadow = " or ".join(f"({item})" for item in prior_raw_whens)
            effective_when = _and_expr(raw_when, _not_expr(shadow) if shadow else "1")
            prior_raw_whens.append(raw_when)
        merge_plan_bits(spec.launch)
        if _defines_have_expr(spec.defines):
            if compile_contexts is None:
                compile_contexts = _compile_contexts_for_entry(
                    compile_shapes, default_dims, derived, inputs, outputs)
            variants: dict[str, dict[str, Any]] = {}
            for ctx in compile_contexts:
                try:
                    if not bool(safe_eval(effective_when, ctx)):
                        continue
                    concrete_defines = _define_values(spec.defines, ctx)
                except Exception:
                    continue
                variants.setdefault(_defines_key(concrete_defines), concrete_defines)
            for concrete_defines in sorted(variants.values(), key=_defines_key):
                idx = kernel_index(spec.source, concrete_defines)
                equalities = [
                    _eq_expr(str(expr), concrete_defines[name])
                    for name, expr in (spec.defines or {}).items()
                    if isinstance(expr, str)
                ]
                step_when = _and_expr(effective_when, *equalities)
                steps.extend(emit_steps(
                    spec.launch,
                    kernel=idx, when=step_when,
                    step_vars=concrete_defines,
                    path_name=spec.name))
        else:
            concrete_defines = _define_values(spec.defines, {})
            idx = kernel_index(spec.source, concrete_defines)
            steps.extend(emit_steps(
                spec.launch,
                kernel=idx, when=effective_when,
                step_vars=concrete_defines,
                path_name=spec.name))

    if not steps:
        raise ValueError("paths produced no launch steps; add a fallback path")
    plan: dict[str, Any] = {"steps": steps}
    if plan_constants:
        plan["constants"] = plan_constants
    if plan_vars:
        plan["vars"] = plan_vars
    return {
        "kernel": sources[0] if len(sources) == 1 else sources,
        "defines": (
            None
            if not any(item for item in defines_list)
            else defines_list
        ),
        "plan": plan,
        "paths": tuple(paths),
    }


def make_entry(
    *,
    kernel: str | Sequence[str] | None = None,
    paths: Sequence[PathSpec] | None = None,
    tensors: list[TensorLike] | tuple[TensorLike, ...],
    expected: Callable[[TensorArgs, dict[str, int]], list[torch.Tensor]],
    dims: dict[str, DimLike] | None = None,
    params: dict[str, int | float | bool | str] | None = None,
    derived: dict[str, int | float | str] | None = None,
    constraints: list[str] | tuple[str, ...] | None = None,
    outputs: list[OutputSpec] | tuple[OutputSpec, ...] | None = None,
    plan: LaunchSpec | dict[str, Any] | bool | None = None,
    dispatch: Callable | None = None,
    atol: float = 1e-5,
    fuzz_atol: float | None = None,
    rtol: float | None = None,
    fuzz_rtol: float | None = None,
    auto_fuzz_seeds: int = 2,
    case_max_elements: int | None = None,
    semantic_variants: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    default_dims, dim_specs = _normalize_dims(
        {"n": 1024} if dims is None else dims)
    params = {str(k): v for k, v in dict(params or {}).items()}
    derived = dict(derived or {})
    overlap = set(params) & set(derived)
    if overlap:
        raise ValueError(
            f"params and derived must not share names: {sorted(overlap)}")
    context_exprs = {**params, **derived}
    tensor_specs = _normalize_tensors(tensors)
    output_specs = tuple(outputs or ())
    case_size_exprs = _case_size_exprs(tensor_specs, output_specs)
    dim_specs = _with_implicit_extent_specs(
        default_dims, dim_specs, tensor_specs, output_specs)
    constraints = tuple(_constraint_expr(item) for item in (constraints or ()))
    names = tuple(spec.name for spec in tensor_specs)
    path_specs = tuple(paths or ())
    defines = None
    effective_case_max_elements = int(case_max_elements or 2_000_000)
    if path_specs:
        if plan is not None:
            raise ValueError("op paths own their launch plans; do not pass plan=")
        lowered = _lower_paths(
            path_specs, tensor_specs, output_specs, default_dims, context_exprs,
            dim_specs=dim_specs, constraints=constraints,
            case_size_exprs=case_size_exprs,
            max_case_elements=effective_case_max_elements)
        kernel = lowered["kernel"]
        defines = lowered.get("defines")
        plan_dict = lowered["plan"]
    elif plan is False:
        plan_dict = None
    elif plan is None:
        plan = launch_auto()
        plan_dict = plan.to_plan(
            tensor_specs, output_specs, default_dims, context_exprs)
    elif isinstance(plan, LaunchSpec):
        plan_dict = plan.to_plan(
            tensor_specs, output_specs, default_dims, context_exprs)
    elif isinstance(plan, dict):
        plan_dict = dict(plan)
    else:
        raise TypeError("plan must be a LaunchSpec, dict, False, or None")
    if kernel is None:
        raise TypeError("make_entry requires kernel= or paths=")

    def _aten(inp, _names=names, _expected=expected):
        current_dims = dims_from_inputs(
            tensor_specs, list(inp), default_dims, context_exprs)
        return _expected(TensorArgs(_names, list(inp)), current_dims)

    effective_rtol = rtol if rtol is not None else atol
    effective_fuzz_atol = fuzz_atol if fuzz_atol is not None else atol * 1.2
    effective_fuzz_rtol = (
        fuzz_rtol if fuzz_rtol is not None else effective_rtol * 1.2)

    entry = {
        "kernel": kernel,
        "defines": defines,
        "aten": _aten,
        "inputs": _inputs_from_specs(tensor_specs, default_dims, context_exprs),
        "dims": default_dims,
        "dim_specs": dim_specs,
        "params": params,
        "derived": derived,
        "constraints": constraints,
        "dispatch": dispatch,
        "atol": atol,
        "fuzz_atol": effective_fuzz_atol,
        "outputs": _outputs_fn(output_specs) if output_specs else None,
        "grid": None,
        "block": None,
        "plan": plan_dict,
        "tensors": tensor_specs,
        "output_specs": output_specs,
        "tensor_names": names,
        "expected_fn": expected,
        "case_size_exprs": case_size_exprs,
        "auto_fuzz_seeds": auto_fuzz_seeds,
        "case_max_elements": (
            None if case_max_elements is None else int(case_max_elements)),
        "path_specs": path_specs,
        "explicit_dims": dims is not None,
    }
    if semantic_variants:
        entry["semantic_variants"] = tuple(dict(item) for item in semantic_variants)
    if rtol is not None:
        entry["rtol"] = rtol
    entry["fuzz_rtol"] = effective_fuzz_rtol
    return entry


def registry_candidate(
    name: str,
    entry: dict[str, Any],
    *,
    validation_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a submit_plan-compatible candidate dict from a registry entry."""
    def semantic_context_keys() -> set[str]:
        keys: set[str] = set()
        for raw in entry.get("semantic_variants") or ():
            if isinstance(raw, dict):
                keys.update(str(k) for k in dict(raw.get("context") or {}))
        return keys

    def strip_variant_owned_plan_vars(raw_plan: dict[str, Any]) -> dict[str, Any]:
        keys = semantic_context_keys()
        if not keys:
            return raw_plan
        plan_copy = {
            key: [dict(step) for step in value]
            if key == "steps" and isinstance(value, list)
            else dict(value)
            if isinstance(value, dict)
            else value
            for key, value in raw_plan.items()
        }
        vars_dict = dict(plan_copy.get("vars") or {})
        for key in keys:
            vars_dict.pop(key, None)
        if vars_dict:
            plan_copy["vars"] = vars_dict
        else:
            plan_copy.pop("vars", None)
        return plan_copy

    path_specs = tuple(entry.get("path_specs") or ())
    artifact = entry
    # Only expression-valued defines depend on the validation population.
    # Fixed paths are already lowered; exporting them again must honor live
    # source and plan overrides, including replacement of one sibling source.
    if any(_defines_have_expr(spec.defines) for spec in path_specs):
        def lower(overrides):
            return _lower_paths(
                path_specs,
                tuple(entry.get("tensors", ())),
                tuple(entry.get("output_specs", ())),
                dict(entry.get("dims", {"n": 1024})),
                {**dict(entry.get("params", {})), **dict(entry.get("derived", {}))},
                dim_specs=dict(entry.get("dim_specs", {})),
                constraints=tuple(entry.get("constraints", ())),
                case_size_exprs=tuple(entry.get("case_size_exprs", ())),
                max_case_elements=int(entry.get("case_max_elements") or 2_000_000),
                validation_overrides=overrides)

        original = lower(None)
        if all(entry.get(key) == original.get(key)
               for key in ("kernel", "plan", "defines")):
            artifact = lower(validation_overrides) if validation_overrides else original
    plan = artifact.get("plan")
    if not isinstance(plan, dict):
        raise ValueError(f"aten_{name} has no registry launch plan")
    plan = strip_variant_owned_plan_vars(plan)
    kernel_source = artifact["kernel"]
    defines = artifact.get("defines")
    candidate = {
        "task_name": f"aten_{name}",
        "kernel_source": {"source": kernel_source},
        "plan": plan,
    }
    if defines:
        candidate["defines"] = defines
    if entry.get("kernel_scratch_mib") is not None:
        candidate["kernel_scratch_mib"] = int(entry["kernel_scratch_mib"])
    outputs = entry.get("outputs")
    if outputs is not None:
        candidate["outputs"] = outputs(dict(entry.get("dims", {"n": 1024})))
    return candidate


def _normalize_dims(raw: dict[str, DimLike]) -> tuple[dict[str, int], dict[str, DimSpec]]:
    defaults: dict[str, int] = {}
    specs: dict[str, DimSpec] = {}
    for key, value in raw.items():
        if isinstance(value, DimSpec):
            spec = value
        elif isinstance(value, int) and not isinstance(value, bool):
            spec = _implicit_dim(value)
        else:
            raise TypeError(
                f"dim {key!r} must be int or DimSpec, got {type(value).__name__}")
        defaults[str(key)] = int(spec.default)
        specs[str(key)] = spec
    return defaults, specs


def _implicit_dim(value: int) -> DimSpec:
    """Bare registry integers are fuzzable defaults, not fixed constants."""
    default = int(value)
    return DimSpec(
        default=default,
        min=0 if default == 0 else 1,
        implicit=True,
    )


def _with_implicit_extent_specs(
    defaults: dict[str, int],
    specs: dict[str, DimSpec],
    tensors: tuple[TensorSpec, ...],
    outputs: tuple[OutputSpec, ...],
) -> dict[str, DimSpec]:
    extent_keys = _extent_symbols(defaults, tensors, outputs)
    inner_keys = _inner_extent_symbols(defaults, tensors, outputs)
    out = dict(specs)
    for key in extent_keys:
        spec = out.get(key)
        if spec is not None and not spec.implicit:
            continue
        default = int(defaults[key])
        if default <= 0:
            continue
        perf_multiple = (32 if key in inner_keys else 16,)
        if spec is None:
            out[key] = size(default, perf_multiple=perf_multiple[0])
        else:
            out[key] = replace(
                spec, perf_multiple_of=spec.perf_multiple_of or perf_multiple)
    return out


_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _extent_symbols(
    defaults: dict[str, int],
    tensors: tuple[TensorSpec, ...],
    outputs: tuple[OutputSpec, ...],
) -> set[str]:
    known = set(defaults)
    symbols: set[str] = set()
    for spec in tensors:
        symbols.update(_shape_symbols(spec.shape, known))
    for spec in outputs:
        symbols.update(_shape_symbols(spec.shape, known))
    return symbols


def _inner_extent_symbols(
    defaults: dict[str, int],
    tensors: tuple[TensorSpec, ...],
    outputs: tuple[OutputSpec, ...],
) -> set[str]:
    known = set(defaults)
    symbols: set[str] = set()
    for spec in (*tensors, *outputs):
        for item in reversed(spec.shape):
            item_symbols = _shape_symbols((item,), known)
            if item_symbols:
                symbols.update(item_symbols)
                break
    return symbols


def _shape_symbols(shape: Shape, known: set[str]) -> set[str]:
    symbols: set[str] = set()
    for item in shape:
        if isinstance(item, str):
            if item.isascii() and item.isidentifier():
                # one ASCII name is its own only token (_IDENT_RE), so the scan is skipped
                if item in known:
                    symbols.add(item)
            else:
                symbols.update(token for token in _IDENT_RE.findall(item)
                               if token in known)
    return symbols


def _validate_dim_spec(spec: DimSpec) -> None:
    for divisor in (*spec.multiple_of, *spec.perf_multiple_of):
        if divisor <= 0:
            raise ValueError("dim multiple_of rules must be positive")
    for base in (*spec.power_of, *spec.perf_power_of):
        if base < 2:
            raise ValueError("dim power_of rules must use base >= 2")
    if not _dim_value_ok(spec, spec.default, perf=False):
        raise ValueError(
            f"dim default {spec.default} violates hard constraints {spec!r}")
    for value in spec.values or ():
        if not _dim_value_ok(spec, value, perf=False):
            raise ValueError(
                f"dim legal value {value} violates hard constraints {spec!r}")
    for value in spec.perf_values or ():
        if not _dim_value_ok(spec, value, perf=True):
            raise ValueError(
                f"dim perf value {value} violates constraints {spec!r}")


def _dim_value_ok(spec: DimSpec, value: int, *, perf: bool) -> bool:
    value = int(value)
    if spec.min is not None and value < spec.min:
        return False
    if spec.max is not None and value > spec.max:
        return False
    if spec.values is not None and value not in spec.values:
        return False
    for divisor in spec.multiple_of:
        if value % divisor != 0:
            return False
    for base in spec.power_of:
        if not _is_power_of_base(value, base):
            return False
    if not perf:
        return True
    if spec.perf_min is not None and value < spec.perf_min:
        return False
    if spec.perf_max is not None and value > spec.perf_max:
        return False
    if spec.perf_values is not None and value not in spec.perf_values:
        return False
    for divisor in spec.perf_multiple_of:
        if value % divisor != 0:
            return False
    for base in spec.perf_power_of:
        if not _is_power_of_base(value, base):
            return False
    return True


def _perf_dim_value(name: str, default: int, spec: DimSpec | None) -> int:
    if spec is None:
        return int(default)
    if spec.perf_values:
        value = int(spec.perf_values[0])
    elif spec.values:
        value = int(spec.values[0])
    else:
        value = int(default)
        if spec.perf_min is not None:
            value = max(value, spec.perf_min)
        if spec.perf_max is not None:
            value = min(value, spec.perf_max)
        for divisor in spec.perf_multiple_of:
            value = _ceil_to_multiple(value, divisor)
        for base in spec.perf_power_of:
            value = _next_power(value, base)
    if not _dim_value_ok(spec, value, perf=True):
        raise ValueError(
            f"dim {name!r} has no valid perf value from default {default}: "
            f"picked {value}, spec={spec!r}")
    return value


def _ceil_to_multiple(value: int, divisor: int) -> int:
    return round_up(value, divisor) * int(divisor)


def _next_power(value: int, base: int) -> int:
    value = max(1, int(value))
    base = int(base)
    out = 1
    while out < value:
        out *= base
    return out


def _is_power_of_base(value: int, base: int) -> bool:
    value = int(value)
    base = int(base)
    if value < 1 or base < 2:
        return False
    while value % base == 0:
        value //= base
    return value == 1


def _shape_tuple(shape: Shape | str | int | None) -> Shape:
    if shape is None:
        return ("n",)
    if isinstance(shape, (str, int)):
        return (shape,)
    return tuple(shape)


def _value_tuple(value: int | str | Sequence[int | str]) -> tuple[int | str, ...]:
    if isinstance(value, (str, int)):
        return (value,)
    return tuple(value)


def _broadcast_value_tuple(
    value: int | str | Sequence[int | str],
    rank: int,
) -> tuple[int | str, ...]:
    values = _value_tuple(value)
    if len(values) == 1:
        return values * rank
    if len(values) != rank:
        raise ValueError("value rank must be 1 or match spatial rank")
    return values


def _normalize_tensors(
    tensors: list[TensorLike] | tuple[TensorLike, ...],
) -> tuple[TensorSpec, ...]:
    specs = []
    for item in tensors:
        if isinstance(item, str):
            specs.append(f32(item))
        elif isinstance(item, TensorSpec):
            specs.append(item)
        else:
            raise TypeError(
                "tensors must contain TensorSpec entries or str names")
    return tuple(specs)


def _auto_launch_params(
    inputs: tuple[TensorSpec, ...],
    outputs: tuple[OutputSpec, ...],
    dims: dict[str, int] | None,
    extras: tuple[Any, ...],
) -> tuple[Any, ...]:
    output_params = (
        tuple(out(spec.name) for spec in outputs)
        if outputs else (out(0),)
    )
    scalar_params = tuple(u32(str(name)) for name in (dims or {}))
    return tuple(spec.name for spec in inputs) + output_params + extras + scalar_params


def _param_to_json(param: Any, in_names: dict[str, int],
                   out_names: dict[str, int]) -> dict[str, Any]:
    if isinstance(param, str):
        if param not in in_names:
            raise ValueError(f"unknown input tensor name {param!r}")
        return {"ptr": "input", "idx": in_names[param]}
    if isinstance(param, PtrParam):
        names = in_names if param.kind == "input" else out_names
        target = param.target
        idx = names[target] if isinstance(target, str) else int(target)
        return {"ptr": param.kind, "idx": idx}
    if isinstance(param, ScalarParam):
        out = {"scalar": param.dtype}
        if isinstance(param.value, str):
            out["expr"] = param.value
        else:
            out["value"] = param.value
        return out
    if isinstance(param, dict):
        return dict(param)
    raise TypeError(f"unsupported launch param {param!r}")


def _inputs_from_specs(
    specs: tuple[TensorSpec, ...],
    default_dims: dict[str, int],
    derived: dict[str, int | float | str],
) -> Callable:
    def _inputs(dims: dict[str, int], seed: int) -> list[torch.Tensor]:
        ctx = _with_derived({**default_dims, **dict(dims)}, derived)
        shapes = [_resolve_shape(spec.shape, ctx) for spec in specs]
        if seed == 0:
            pair = _first_compatible_any_pair(specs, shapes)
            paired: dict[int, torch.Tensor] = {}
            if pair is not None:
                i, j = pair
                a, b = adversarial_pair(shapes[i])
                paired[i] = _apply_stable_float(a, specs[i].stable)
                paired[j] = _apply_stable_float(b, specs[j].stable)
            return [
                paired[i] if i in paired else _adversarial_tensor(spec, shapes[i], ctx)
                for i, spec in enumerate(specs)
            ]
        return [
            _random_tensor(spec, shapes[i], seed + i * 1000, ctx)
            for i, spec in enumerate(specs)
        ]
    return _inputs


def _first_compatible_any_pair(
    specs: tuple[TensorSpec, ...],
    shapes: list[tuple[int, ...]],
) -> tuple[int, int] | None:
    for i, left in enumerate(specs):
        if left.dtype != "float32" or left.legal != ANY:
            continue
        for j in range(i + 1, len(specs)):
            right = specs[j]
            if right.dtype == "float32" and right.legal == ANY \
                    and shapes[i] == shapes[j]:
                return i, j
    return None


def _adversarial_tensor(spec: TensorSpec, shape: tuple[int, ...],
                        dims: dict[str, int]) -> torch.Tensor:
    legal = spec.legal
    if spec.dtype == "float32":
        return _apply_stable_float(
            _adversarial_float(shape, legal), spec.stable)
    if spec.dtype == "int64":
        return _adversarial_int(shape, legal, dims)
    if spec.dtype == "bool":
        total = _numel(shape)
        vals = torch.arange(total, device="cuda", dtype=torch.int64) % 2
        return vals.reshape(shape).bool()
    raise ValueError(f"unsupported tensor dtype {spec.dtype!r}")


def _random_tensor(spec: TensorSpec, shape: tuple[int, ...], seed: int,
                   dims: dict[str, int]) -> torch.Tensor:
    legal = spec.legal
    if spec.dtype == "float32":
        return _apply_stable_float(
            _random_float(shape, seed, legal), spec.stable)
    if spec.dtype == "int64":
        return _random_int(shape, seed, legal, dims)
    if spec.dtype == "bool":
        g = torch.Generator(device="cuda").manual_seed(seed)
        return (torch.rand(shape, device="cuda", generator=g) < 0.5)
    raise ValueError(f"unsupported tensor dtype {spec.dtype!r}")


def _adversarial_float(shape: tuple[int, ...], spec: ValueSpec) -> torch.Tensor:
    if spec == ANY:
        return special_values(_numel(shape)).reshape(shape)
    if spec.kind == "bounded":
        base = adversarial_unit(shape)[0]
        lo = float(spec.min)
        hi = float(spec.max)
        return ((base + 0.99) / 1.98) * (hi - lo) + lo
    values = special_values(_numel(shape)).reshape(shape)
    if spec.finite:
        values = torch.nan_to_num(values, nan=0.0, posinf=1.0, neginf=-1.0)
    elif spec.no_nan:
        values = torch.nan_to_num(
            values, nan=0.0, posinf=float("inf"), neginf=-float("inf"))
    return _apply_float_bounds(values, spec)


def _random_float(shape: tuple[int, ...], seed: int, spec: ValueSpec) -> torch.Tensor:
    if spec.kind == "bounded" and spec.min is not None and spec.max is not None:
        g = torch.Generator(device="cuda").manual_seed(seed)
        lo = float(spec.min)
        hi = float(spec.max)
        return torch.rand(shape, device="cuda", generator=g) * (hi - lo) + lo
    values = seeded_randn(shape, seed)
    return _apply_float_bounds(values, spec)


def _apply_float_bounds(values: torch.Tensor, spec: ValueSpec) -> torch.Tensor:
    stable_only = spec.kind == "stable"
    if spec.min is not None or spec.max is not None:
        lo = -float("inf") if spec.min is None else float(spec.min)
        hi = float("inf") if spec.max is None else float(spec.max)
        clamped = values.clamp(lo, hi)
        values = torch.where(torch.isfinite(values), clamped, values) if stable_only else clamped
    if spec.amax is not None:
        clamped = values.clamp(-float(spec.amax), float(spec.amax))
        values = torch.where(torch.isfinite(values), clamped, values) if stable_only else clamped
    if spec.amin is not None:
        amin = float(spec.amin)
        signs = torch.where(values < 0, -1.0, 1.0)
        values = torch.where(values.abs() < amin, signs * amin, values)
    if spec.finite:
        replacement = 0.0
        if spec.amin is not None:
            replacement = float(spec.amin)
        values = torch.nan_to_num(values, nan=replacement,
                                  posinf=float(spec.amax or 1.0),
                                  neginf=-float(spec.amax or 1.0))
    elif spec.no_nan:
        replacement = 0.0
        if spec.amin is not None:
            replacement = float(spec.amin)
        values = torch.nan_to_num(
            values, nan=replacement,
            posinf=float("inf"), neginf=-float("inf"))
    return values


def _apply_stable_float(
    values: torch.Tensor,
    spec: ValueSpec | None,
) -> torch.Tensor:
    if spec is None or spec == ANY:
        return values
    return _apply_float_bounds(values, spec)


def _adversarial_int(shape: tuple[int, ...], spec: ValueSpec,
                     dims: dict[str, int]) -> torch.Tensor:
    if spec.kind in ("index", "offsets"):
        low, high = _index_bounds(spec, dims)
        if spec.kind == "offsets":
            total = _numel(shape)
            if total == 0:
                return torch.empty(shape, device="cuda", dtype=torch.int64)
            span = max(1, high - low)
            vals = low + (torch.arange(total, device="cuda", dtype=torch.int64)
                          * span // max(1, total))
            vals = vals.clamp(low, high - 1)
            vals[0] = low
            return vals.reshape(shape)
        vals = torch.tensor([low, max(low, high - 1), (low + high - 1) // 2],
                            device="cuda", dtype=torch.int64)
        return vals.repeat((_numel(shape) + vals.numel() - 1) // vals.numel())[
            :_numel(shape)].reshape(shape)
    if spec.kind == "unique_index":
        return _unique_indices(shape, 0, spec, dims)
    if spec.kind == "window_indices":
        return _window_indices(shape, 0, spec, dims)
    vals = torch.tensor([0, 1, -1, 2**31 - 1, -(2**31)],
                        device="cuda", dtype=torch.int64)
    return vals.repeat((_numel(shape) + vals.numel() - 1) // vals.numel())[
        :_numel(shape)].reshape(shape)


def _random_int(shape: tuple[int, ...], seed: int, spec: ValueSpec,
                dims: dict[str, int]) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    if spec.kind in ("index", "offsets"):
        low, high = _index_bounds(spec, dims)
        vals = torch.randint(low, high, shape, device="cuda",
                             generator=g, dtype=torch.int64)
        if spec.kind == "offsets":
            vals = vals.flatten().sort()[0]
            if vals.numel():
                vals[0] = low
            vals = vals.reshape(shape)
        return vals
    if spec.kind == "unique_index":
        return _unique_indices(shape, seed, spec, dims)
    if spec.kind == "window_indices":
        return _window_indices(shape, seed, spec, dims)
    lo = -128 if spec.min is None else int(spec.min)
    hi = 128 if spec.max is None else int(spec.max) + 1
    return torch.randint(lo, hi, shape, device="cuda",
                         generator=g, dtype=torch.int64)


def _unique_indices(shape: tuple[int, ...], seed: int, spec: ValueSpec,
                    dims: dict[str, int]) -> torch.Tensor:
    low, high = _index_bounds(spec, dims)
    width = high - low
    if not shape:
        raise ValueError("unique_index requires a non-scalar tensor")
    cols = int(shape[-1])
    if cols > width:
        raise ValueError(
            f"unique_index last dimension {cols} exceeds domain width {width}")
    rows = max(1, _numel(shape) // max(1, cols))
    base = torch.arange(cols, device="cuda", dtype=torch.int64)
    row_offsets = torch.arange(rows, device="cuda", dtype=torch.int64)
    step = (int(seed) * 13 + 1) % width
    if step == 0:
        step = 1
    values = (base.unsqueeze(0) + row_offsets.unsqueeze(1) * step) % width
    return (values + low).reshape(shape)


def _window_indices(shape: tuple[int, ...], seed: int, spec: ValueSpec,
                    dims: dict[str, int]) -> torch.Tensor:
    def resolve(value):
        if isinstance(value, str):
            return int(safe_eval_int(value, dims))
        return int(value)

    spatial_raw, kernel_raw, stride_raw, padding_raw = spec.params
    spatial = tuple(resolve(v) for v in spatial_raw)
    kernel = tuple(resolve(v) for v in kernel_raw)
    stride = tuple(resolve(v) for v in stride_raw)
    padding = tuple(resolve(v) for v in padding_raw)
    rank = len(spatial)
    if rank < 1:
        raise ValueError("window_indices spatial rank must be >= 1")
    if len(shape) < rank:
        raise ValueError(
            "window_indices tensor rank must include output spatial dims")
    if not (len(kernel) == len(stride) == len(padding) == rank):
        raise ValueError("window_indices parameter ranks must match")
    total = _numel(shape)
    flat = torch.arange(total, device="cuda", dtype=torch.int64)
    out_spatial = tuple(int(v) for v in shape[-rank:])
    coords: list[torch.Tensor] = []
    div = 1
    for out_dim in reversed(out_spatial):
        coords.append((flat // div) % max(1, int(out_dim)))
        div *= max(1, int(out_dim))
    coords.reverse()

    g = None if seed == 0 else torch.Generator(device="cuda").manual_seed(seed)
    flat_spatial = torch.zeros(total, device="cuda", dtype=torch.int64)
    input_stride = 1
    for i in range(rank - 1, -1, -1):
        size = max(1, int(spatial[i]))
        window_start = coords[i] * int(stride[i]) - int(padding[i])
        start = window_start.clamp(0, size - 1)
        end = (window_start + int(kernel[i]) - 1).clamp(0, size - 1)
        if g is None:
            selected = start
        else:
            span = (end - start + 1).clamp(min=1)
            selected = start + (
                torch.randint(
                    0, max(1, int(kernel[i])), (total,), device="cuda",
                    generator=g, dtype=torch.int64)
                % span
            )
        flat_spatial += selected * input_stride
        input_stride *= size
    return flat_spatial.reshape(shape).to(torch.int64)


def _index_bounds(spec: ValueSpec, dims: dict[str, int]) -> tuple[int, int]:
    def resolve(value):
        if isinstance(value, str):
            return int(safe_eval_int(value, dims))
        return int(value)
    low = resolve(0 if spec.index_low is None else spec.index_low)
    high = resolve(spec.index_high)
    if high <= low:
        raise ValueError(f"invalid index domain [{low}, {high})")
    return low, high


def dims_from_inputs(
    specs: tuple[TensorSpec, ...],
    inputs: list[torch.Tensor],
    default_dims: dict[str, int],
    derived: dict[str, int | float | str],
    *,
    include_defaults: bool = True,
    include_derived: bool = True,
) -> dict[str, int | float]:
    dims: dict[str, int | float]
    if include_defaults or not inputs:
        dims = dict(default_dims)
    else:
        dims = {}
    for spec, tensor in zip(specs, inputs):
        for sym, actual in zip(spec.shape, tensor.shape):
            if isinstance(sym, str) and sym in dims:
                dims[sym] = int(actual)
            elif isinstance(sym, str) and sym in default_dims:
                dims[sym] = int(actual)
    if include_derived:
        return _with_derived(dims, derived)
    return {str(k): v for k, v in dims.items()}


def _with_derived(
    dims: dict[str, int | float],
    derived: dict[str, int | float | str],
) -> dict[str, int | float]:
    out: dict[str, int | float] = dict(dims)
    for key, expr in derived.items():
        if isinstance(expr, (int, float)):
            out[key] = expr
        else:
            out[key] = safe_eval(str(expr), out)
    return {str(k): v for k, v in out.items()}


def _resolve_shape(shape: Shape, dims: dict[str, int]) -> tuple[int, ...]:
    out: list[int] = []
    for dim in shape:
        if isinstance(dim, int):
            out.append(dim if type(dim) is int else int(dim))       # a bool or an int subclass becomes a plain int
        elif _is_plain_name(dim, dims) and type(dims[dim]) is int:
            out.append(dims[dim])                                   # what safe_eval_int gives for a plain int dim
        else:
            out.append(safe_eval_int(dim, dims))
    return tuple(out)


def _outputs_fn(outputs: tuple[OutputSpec, ...]) -> Callable:
    def _fn(dims: dict[str, int]) -> list[str]:
        return [
            f"{spec.dtype};n={_shape_product_expr(spec.shape)}"
            for spec in outputs
        ]
    return _fn


def _shape_product_expr(shape: Shape) -> str:
    if not shape:
        return "1"
    return " * ".join(str(dim) for dim in shape)


def _case_size_exprs(
    tensors: tuple[TensorSpec, ...],
    outputs: tuple[OutputSpec, ...],
) -> tuple[str, ...]:
    return tuple(
        _shape_product_expr(spec.shape)
        for spec in (*tensors, *outputs)
    )


def _numel(shape: tuple[int, ...]) -> int:
    total = 1
    for dim in shape:
        total *= int(dim)
    return total
