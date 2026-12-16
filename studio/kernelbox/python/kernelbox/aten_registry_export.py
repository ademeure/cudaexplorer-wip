"""Torch-free submit_plan payload export for the embedded ATen registry."""
from __future__ import annotations

import contextlib
import copy
import importlib
import random
import re
import sys
import types
from pathlib import Path
from typing import Any

from kernelbox.safe_eval import safe_eval


class _LazyPoison:
    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, name: str):
        return _LazyPoison(f"{self._name}.{name}")

    def __getitem__(self, key):
        return _LazyPoison(f"{self._name}[{key!r}]")

    def __call__(self, *args, **kwargs):
        raise RuntimeError(
            f"{self._name} was called during submit_plan export; "
            "export must not execute local tensor/oracle code")

    def __repr__(self) -> str:
        return f"<export-only {self._name}>"


class _LazyModule(types.ModuleType):
    def __getattr__(self, name: str):
        value = _LazyPoison(f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value


def _ref_kernels_dir() -> Path:
    """Source dir of the real registry package (kernelbox/ref_kernels since
    RESPLIT 5.5).  Derived from THIS file, never from the repo layout: the
    old ``<repo>/torch_graph/cuda_ref_kernels`` sources are gone (5.5) and
    the alias package dir moved to the ``torchgraph/`` unit (5.6), so a
    repo-root-relative path here silently breaks on every move."""
    return Path(__file__).resolve().parent / "ref_kernels"


# The registry's own package. The export takes registry_module in this spelling.
_REGISTRY_PACKAGE = "kernelbox.ref_kernels"
# The export loads a second copy of the registry sources, with torch and numpy poisoned, under this
# private top-level name. A name of its own keeps the copy apart from the real kernelbox.ref_kernels
# modules, which stay importable with the real torch while the export runs, and no import hook
# claims it: kernelbox's moved-module finder serves only kernelbox.* names, and torchgraph's alias
# finder only torch_graph.cuda_ref_kernels.* names. Nothing outside this module imports it.
_EXPORT_PACKAGE = "_kernelbox_ref_kernels_export"


def _tracked_module(name: str) -> bool:
    return (
        name in {"torch", "numpy", "kernelbox.test_inputs"}
        or name == _EXPORT_PACKAGE
        or name.startswith(_EXPORT_PACKAGE + ".")
    )


_MISSING = object()


def _export_module(name: str) -> types.ModuleType:
    """The export's copy of the registry module ``name``, a ``kernelbox.ref_kernels.<mod>`` name.
    Call it only inside ``_export_import_context()``."""
    if not name.startswith(_REGISTRY_PACKAGE + "."):
        raise ValueError(
            f"registry module {name!r} is not a module of {_REGISTRY_PACKAGE}: the export loads "
            f"only KernelBox's own registry, so name it as {_REGISTRY_PACKAGE}.<module>, "
            f"for example {_REGISTRY_PACKAGE}._registry_ptx")
    return importlib.import_module(_EXPORT_PACKAGE + name[len(_REGISTRY_PACKAGE):])


@contextlib.contextmanager
def _export_import_context():
    saved = {
        name: module
        for name, module in list(sys.modules.items())
        if _tracked_module(name)
    }
    for name in list(sys.modules):
        if _tracked_module(name):
            sys.modules.pop(name, None)

    # A synthetic package anchor: `_kernelbox_ref_kernels_export.<mod>` loads the real registry
    # sources (kernelbox/ref_kernels) a second time, with torch and numpy poisoned. Their relative
    # imports resolve inside the anchor, so the copy never touches the real modules.
    export_pkg = types.ModuleType(_EXPORT_PACKAGE)
    export_pkg.__path__ = [str(_ref_kernels_dir())]

    sys.modules["torch"] = _LazyModule("torch")
    sys.modules["numpy"] = _LazyModule("numpy")
    sys.modules[_EXPORT_PACKAGE] = export_pkg
    # The import system also binds the poisoned kernelbox.test_inputs as an attribute of the real
    # kernelbox package, where `from kernelbox import test_inputs` would find it afterwards.
    package = vars(sys.modules["kernelbox"]) if "kernelbox" in sys.modules else {}
    test_inputs_attr = package.get("test_inputs", _MISSING)
    try:
        yield
    finally:
        if test_inputs_attr is _MISSING:
            package.pop("test_inputs", None)
        else:
            package["test_inputs"] = test_inputs_attr
        for name in list(sys.modules):
            if _tracked_module(name):
                sys.modules.pop(name, None)
        sys.modules.update(saved)


def _pattern_matches(pattern: str, *texts: str) -> bool:
    if not pattern:
        return True
    if any(pattern in text for text in texts):
        return True
    try:
        regex = re.compile(pattern)
    except re.error:
        return False
    return any(regex.search(text) for text in texts)


def _parse_names(names: str) -> set[str]:
    out: set[str] = set()
    for part in re.split(r"[\s,]+", names.strip()):
        if part:
            out.add(part[5:] if part.startswith("aten_") else part)
    return out


def registry_submit_plan_payloads(
    *,
    registry_module: str = "kernelbox.ref_kernels.registry",
    ops_attr: str = "",
    pattern: str = "",
    names: str = "",
    limit: int = 3,
    repeat: int = 1,
    shuffle_seed: int = -1,
    benchtime: float = 1.0,
    validation_overrides: dict[str, Any] | None = None,
    debug: dict[str, Any] | bool | None = None,
    include_meta: bool = False,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Return selected ATen names and submit_plan-compatible payloads.

    ``registry_module`` names a registry of ``kernelbox.ref_kernels`` (``registry``,
    ``_registry_ptx``, ...); any other module is refused with a ValueError."""
    with _export_import_context():
        registry = _export_module(registry_module)
        registry_dsl = _export_module(f"{_REGISTRY_PACKAGE}.registry_dsl")
        ops_name = ops_attr or _default_ops_attr(registry_module)
        op_map = getattr(registry, ops_name)

        exact = _parse_names(names)
        selected = sorted(
            name for name, op in op_map.items()
            if isinstance(op.get("plan"), dict)
        )
        if exact:
            selected = [name for name in selected if name in exact]
        if pattern:
            selected = [
                name for name in selected
                if _pattern_matches(pattern, name, f"aten_{name}")
            ]
        if shuffle_seed >= 0:
            rng = random.Random(shuffle_seed)
            rng.shuffle(selected)
        if limit > 0:
            selected = selected[:limit]
        selected = selected * max(1, repeat)

        payloads: list[dict[str, Any]] = []
        for name in selected:
            entry = op_map[name]
            merged_overrides = dict(entry.get("validation_overrides") or {})
            if validation_overrides:
                merged_overrides.update(validation_overrides)
            candidate = registry_dsl.registry_candidate(
                name, entry,
                validation_overrides=merged_overrides)
            _expand_legacy_expression_defines(
                candidate, entry, merged_overrides)
            kernel_source = candidate["kernel_source"]
            if isinstance(kernel_source, dict):
                kernel_source = kernel_source["source"]
            payload = {
                "task_name": candidate["task_name"],
                "kernel_source": kernel_source,
                "defines": candidate.get("defines"),
                "plan": candidate["plan"],
                "outputs": candidate.get("outputs", 1),
                "benchtime": float(benchtime),
            }
            if candidate.get("kernel_scratch_mib") is not None:
                payload["kernel_scratch_mib"] = int(
                    candidate["kernel_scratch_mib"])
            if merged_overrides:
                payload["validation_overrides"] = merged_overrides
            if debug:
                payload["debug"] = debug
            if include_meta:
                dims = dict(entry.get("dims", {"n": 1024}))
                dim_specs = dict(entry.get("dim_specs", {}))
                params = dict(entry.get("params", {}))
                derived = dict(entry.get("derived", {}))
                context_exprs = {**params, **derived}
                constraints = tuple(entry.get("constraints", ()))
                case_size_exprs = tuple(
                    entry.get("case_size_exprs", ()))
                max_case_elements = int(
                    entry.get("case_max_elements") or 2_000_000)
                payload["_registry_meta"] = {
                    "op_name": name,
                    "dims": {str(k): int(v) for k, v in dims.items()},
                    "params": dict(params),
                    "dim_specs": {
                        str(k): _dim_spec_to_json(v)
                        for k, v in dim_specs.items()
                    },
                    "debug_shapes": [
                        list(shape)
                        for shape in registry_dsl.shape_cases(
                            dims, dim_specs, derived=context_exprs,
                            regime="debug", constraints=constraints,
                            case_size_exprs=case_size_exprs,
                            max_case_elements=max_case_elements)
                    ],
                    "perf_shapes": [
                        list(shape)
                        for shape in registry_dsl.shape_cases(
                            dims, dim_specs, derived=context_exprs,
                            regime="perf", constraints=constraints,
                            case_size_exprs=case_size_exprs,
                            max_case_elements=max_case_elements)
                    ],
                    "constraints": list(constraints),
                    "case_size_exprs": list(case_size_exprs),
                    "case_max_elements": max_case_elements,
                }
            payloads.append(payload)

    return selected, payloads


def _expand_legacy_expression_defines(
    candidate: dict[str, Any],
    entry: dict[str, Any],
    validation_overrides: dict[str, Any],
) -> None:
    """Expand expression-valued defines for non-DSL registry entries.

    The DSL path machinery already turns ``defines={"X": "dim_expr"}`` into
    concrete source variants plus step-local vars.  The BF16 registry predates
    that DSL, so this mirrors the relevant lowering for entries whose
    ``kernel``/``defines`` are already list-shaped.
    """
    defines = candidate.get("defines")
    if not isinstance(defines, list) or not any(
            _defines_have_expr(item) for item in defines
            if isinstance(item, dict)):
        return
    source_obj = candidate.get("kernel_source")
    if not isinstance(source_obj, dict):
        return
    sources = source_obj.get("source")
    if not isinstance(sources, list) or len(sources) != len(defines):
        return
    plan = candidate.get("plan")
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
        return
    # Candidate plans for legacy entries are often the registry object's plan
    # dict. Work on a private copy so expanding one op or repeated export does
    # not mutate shared module state.
    plan = copy.deepcopy(plan)
    candidate["plan"] = plan
    sources = list(sources)
    source_obj["source"] = sources

    contexts = _legacy_define_contexts(entry, validation_overrides)
    new_sources: list[str] = []
    new_defines: list[dict[str, Any] | None] = []
    index_map: dict[tuple[int, str], int] = {}
    concrete_by_old: dict[int, list[dict[str, Any] | None]] = {}

    def add_variant(old_index: int,
                    concrete: dict[str, Any] | None) -> int:
        key = (old_index, _defines_key(concrete))
        if key in index_map:
            return index_map[key]
        index = len(new_sources)
        index_map[key] = index
        source = sources[old_index]
        if concrete:
            prefix = "\n".join(
                f"#define {key} {_c_macro_value(value)}"
                for key, value in sorted(concrete.items())
            )
            source = (
                prefix
                + "\n"
                + source
                + "\n// kbox_define_variant: "
                + _defines_key(concrete)
                + "\n")
        new_sources.append(source)
        # Defines are baked into the source for list-valued legacy variants.
        # This avoids deployed cache/compile paths that do not reliably apply
        # per-source define lists, while preserving the registry-level define
        # expressions that generated these variants.
        new_defines.append(None)
        return index

    for i, raw_defines in enumerate(defines):
        if not _defines_have_expr(raw_defines):
            concrete = None if not raw_defines else dict(raw_defines)
            concrete_by_old[i] = [concrete]
            add_variant(i, concrete)
            continue
        variants: dict[str, dict[str, Any]] = {}
        for ctx in contexts:
            try:
                concrete = {
                    str(k): _define_value(v, ctx)
                    for k, v in (raw_defines or {}).items()
                }
            except Exception:
                continue
            variants.setdefault(_defines_key(concrete), concrete)
        if not variants:
            variants[_defines_key({})] = {}
        ordered = [variants[key] for key in sorted(variants)]
        concrete_by_old[i] = ordered
        for concrete in ordered:
            add_variant(i, concrete)

    covered_exprs: list[str] = []
    for raw_step in plan["steps"]:
        if not isinstance(raw_step, dict):
            continue
        old_kernel = int(raw_step.get("kernel", 0))
        if not _defines_have_expr(defines[old_kernel] if old_kernel < len(defines) else None):
            continue
        raw_when = str(raw_step.get("when") or "1")
        for concrete in concrete_by_old.get(old_kernel, []):
            if concrete:
                covered_exprs.append(_substitute_define_vars(raw_when, concrete))

    new_steps: list[dict[str, Any]] = []
    for raw_step in plan["steps"]:
        if not isinstance(raw_step, dict):
            continue
        old_kernel = int(raw_step.get("kernel", 0))
        variants = concrete_by_old.get(old_kernel, [None])
        for concrete in variants:
            step = dict(raw_step)
            step["kernel"] = add_variant(old_kernel, concrete)
            if concrete:
                existing = dict(step.get("vars") or {})
                step["vars"] = {**existing, **concrete}
            elif step.get("when") and covered_exprs:
                original_when = str(step["when"])
                static_exclusion = "not (" + " or ".join(
                    f"({expr})" for expr in covered_exprs) + ")"
                step["when"] = f"({original_when}) and ({static_exclusion})"
            new_steps.append(step)

    source_obj["source"] = new_sources
    candidate["defines"] = (
        None if not any(item for item in new_defines) else new_defines)
    plan["steps"] = new_steps


def _defines_have_expr(defines: Any) -> bool:
    return isinstance(defines, dict) and any(
        isinstance(value, str) for value in defines.values())


def _defines_key(defines: dict[str, Any] | None) -> str:
    import json
    return json.dumps(defines or {}, sort_keys=True, separators=(",", ":"))


def _define_value(value: Any, ctx: dict[str, Any]) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    result = safe_eval(str(value), ctx)
    if isinstance(result, bool):
        return int(result)
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return result


def _substitute_define_vars(expr: str, defines: dict[str, Any]) -> str:
    out = str(expr)
    for key, value in sorted(defines.items(), key=lambda item: -len(item[0])):
        if isinstance(value, str):
            replacement = repr(value)
        else:
            replacement = str(int(value) if isinstance(value, bool) else value)
        out = re.sub(rf"\b{re.escape(str(key))}\b", replacement, out)
    return out


def _c_macro_value(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, str):
        return value
    return str(value)


def _legacy_define_contexts(
    entry: dict[str, Any],
    validation_overrides: dict[str, Any],
) -> list[dict[str, Any]]:
    dims = dict(entry.get("dims") or {"n": 1024})
    keys = list(dims)
    shapes: list[tuple[int, ...]] = []
    for shape_list in (
            validation_overrides.get("fuzz_shapes"),
            validation_overrides.get("bench_shapes")):
        if isinstance(shape_list, list):
            for shape in shape_list:
                if isinstance(shape, (list, tuple)):
                    item = tuple(int(v) for v in shape)
                    if len(item) == len(keys) and item not in shapes:
                        shapes.append(item)
    for case in validation_overrides.get("cases") or ():
        if isinstance(case, dict) and isinstance(case.get("shape"), (list, tuple)):
            item = tuple(int(v) for v in case["shape"])
            if len(item) == len(keys) and item not in shapes:
                shapes.append(item)
    default_shape = tuple(int(dims[key]) for key in keys)
    if default_shape not in shapes:
        shapes.append(default_shape)

    out = []
    for shape in shapes:
        ctx = {key: int(value) for key, value in zip(keys, shape)}
        for key, expr in dict(entry.get("derived") or {}).items():
            try:
                ctx[str(key)] = safe_eval(str(expr), ctx)
            except Exception:
                pass
        out.append(ctx)
    return out


def _default_ops_attr(registry_module: str) -> str:
    """Derive the OPS attr from the declared SSOT,
    `registry_variants.REGISTRY_VARIANT_MODULES` (lazy import — safe inside
    the export context: that module only touches importlib).  Unknown
    modules keep the "OPS" fallback.
    """
    from kernelbox.ref_kernels.registry_variants import (
        REGISTRY_VARIANT_MODULES)
    for mod_name, ops_attr in REGISTRY_VARIANT_MODULES.values():
        if mod_name == registry_module:
            return ops_attr
    return "OPS"


def _dim_spec_to_json(spec: Any) -> dict[str, Any]:
    return {
        "default": int(getattr(spec, "default", 1)),
        "min": getattr(spec, "min", None),
        "max": getattr(spec, "max", None),
        "perf_min": getattr(spec, "perf_min", None),
        "perf_max": getattr(spec, "perf_max", None),
        "values": list(getattr(spec, "values", None) or ()),
        "perf_values": list(getattr(spec, "perf_values", None) or ()),
        "multiple_of": list(getattr(spec, "multiple_of", ()) or ()),
        "perf_multiple_of": list(getattr(spec, "perf_multiple_of", ()) or ()),
        "power_of": list(getattr(spec, "power_of", ()) or ()),
        "perf_power_of": list(getattr(spec, "perf_power_of", ()) or ()),
        "implicit": bool(getattr(spec, "implicit", False)),
    }
