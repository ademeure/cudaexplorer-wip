#!/usr/bin/env python3
"""Prove a registry refactor is behavior-preserving — on CPU, no GPU needed.

Many of the planned registry cleanups (collapse duplicate factories, move
variant attachment inline, de-duplicate shape formulas, re-section by family)
must NOT change any executed behavior. This tool fingerprints the full
behavioral content of every registry entry so a refactor can be proven
byte-identical before/after.

What determines GPU behavior, and is therefore fingerprinted per op:
  - kernel source(s), defines, plan, params, derived, constraints, dispatch,
  - tensors/dims/dim_specs/output_specs, outputs, tensor_names,
  - atol/rtol/fuzz_atol/fuzz_rtol/auto_fuzz_seeds/case_* knobs,
  - broadcast_specs / path_specs,
  - every semantic_variant record (tag, specialization, argument_variants,
    context, aten_overload) INCLUDING the source + captured-closure values of
    its inputs_fn / expected_fn callables.

Callables are canonicalized by inspect.getsource when available, else by
qualname + bytecode hash, plus a repr of their __closure__ cell contents (so
two factory-built lambdas that share source text but capture different values
fingerprint differently). Variants are keyed by tag, so pure reordering does
NOT flag — only a real content change does.

Because the executed exact-cases are generated deterministically from the
variant records + fuzz_shapes, identical per-op fingerprints guarantee
identical generated cases, kernels, plans, and references — i.e. identical
behavior. (Deep numerical equivalence is still confirmed by the GPU gate;
this tool is the cheap CPU pre-check that catches accidental behavior changes.)

Usage:
  # snapshot BEFORE a refactor:
  PYTHONPATH="$PWD" python scripts/registry_equivalence.py --save /tmp/before.json
  # ... do the refactor ...
  # prove nothing behavioral changed:
  PYTHONPATH="$PWD" python scripts/registry_equivalence.py --compare /tmp/before.json
  # other registries:
  ... --module ptx|fast|bf16|f64   (default: base)
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from torch_graph.cuda_ref_kernels.registry_variants import REGISTRY_VARIANT_MODULES as _MODULES

# Keys whose value is purely cosmetic or run-environment and does not change the
# kernel-vs-aten comparison. Keep this list SMALL and justified.
_IGNORED_KEYS: set[str] = set()


def _load_ops(module_key: str) -> dict[str, dict]:
    import importlib

    mod_name, attr = _MODULES[module_key]
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr)


import re

_HEX_ID = re.compile(r"0x[0-9a-fA-F]+")
_MAX_DEPTH = 12          # entry fields (plan can nest a few levels)
_CLOSURE_BUDGET = 3      # closures capture scalars/op-refs/small lists, not trees


def _stable_repr(value: Any) -> str:
    """id-free repr so fingerprints are deterministic across runs."""
    return _HEX_ID.sub("0xID", repr(value))


def _canon_callable(fn: Any, budget: int) -> Any:
    try:
        src = inspect.getsource(fn).strip()
    except (OSError, TypeError):
        code = getattr(fn, "__code__", None)
        src = (getattr(fn, "__qualname__", type(fn).__name__)
               + ":" + (hashlib.sha1(code.co_code).hexdigest() if code else "nocode"))
    cells = []
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            cells.append(_canon(cell.cell_contents, budget))
        except ValueError:
            cells.append("<empty cell>")
    # Factory-built lambdas bind state via __defaults__/__kwdefaults__ too (e.g.
    # gelu's expected lambda binds name='tanh' as a default with an EMPTY
    # closure). Capturing only __closure__ would miss those — so include both.
    out = {"__callable__": src, "closure": cells}
    defaults = getattr(fn, "__defaults__", None)
    if defaults:
        out["defaults"] = [_canon(d, budget) for d in defaults]
    kwdefaults = getattr(fn, "__kwdefaults__", None)
    if kwdefaults:
        out["kwdefaults"] = {str(k): _canon(v, budget) for k, v in sorted(kwdefaults.items())}
    return out


def _canon(value: Any, depth: int = _MAX_DEPTH) -> Any:
    """Canonicalize an arbitrary registry value to a deterministic JSON-able form.

    ``depth`` is a remaining-budget counter: it bounds recursion (registry plans
    nest a few levels; closures may capture large/cyclic objects, so closure
    contents get a small budget) and prevents RecursionError / blow-up.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if depth <= 0:
        return {"__deep__": type(value).__name__}
    if isinstance(value, bytes):
        return {"__bytes__": hashlib.sha1(value).hexdigest()}
    # torch scalars/ops/dtypes have stable, id-free str() — use it directly.
    mod = type(value).__module__ or ""
    if mod.startswith("torch"):
        try:
            import torch
            if isinstance(value, torch.Tensor):
                return {"__tensor__": f"{tuple(value.shape)}:{value.dtype}"}
        except Exception:
            pass
        return {"__torch__": _stable_repr(value)}
    if callable(value):
        return _canon_callable(value, min(depth - 1, _CLOSURE_BUDGET))
    if isinstance(value, dict):
        return {str(k): _canon(v, depth - 1)
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canon(v, depth - 1) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_stable_repr(_canon(v, depth - 1)) for v in value)
    # Our own spec dataclasses (TensorSpec/DimSpec/...) — recurse their fields.
    if mod.startswith(("torch_graph", "kernelbox")):
        d = getattr(value, "__dict__", None)
        if d is not None:
            return {"__obj__": type(value).__name__, "fields": _canon(d, depth - 1)}
    # Anything else: type name + id-free repr (deterministic, no deep recursion).
    return {"__type__": type(value).__name__, "repr": _stable_repr(value)}


def _canon_variants(entry: dict) -> dict[str, Any]:
    """Variants keyed by tag so reordering does not flag; content changes do."""
    out: dict[str, Any] = {}
    for idx, raw in enumerate(entry.get("semantic_variants") or ()):
        if not isinstance(raw, dict):
            out[f"__nondict_{idx}"] = _canon(raw)
            continue
        tag = str(raw.get("tag") or f"variant_{idx}")
        rec = {k: _canon(v) for k, v in raw.items() if k != "tag"}
        if tag in out:  # duplicate tags would collide; keep both, flagged
            tag = f"{tag}__dup{idx}"
        out[tag] = rec
    return out


def fingerprint_entry(entry: dict) -> dict[str, Any]:
    fields = {
        k: _canon(v)
        for k, v in entry.items()
        if k not in ("semantic_variants",) and k not in _IGNORED_KEYS
    }
    fields["__variants__"] = _canon_variants(entry)
    blob = json.dumps(fields, sort_keys=True, default=str)
    return {
        "hash": hashlib.sha256(blob.encode()).hexdigest(),
        "variant_count": len([v for v in (entry.get("semantic_variants") or ()) if isinstance(v, dict)]),
        "fields": fields,
    }


def fingerprint(ops: dict[str, dict]) -> dict[str, Any]:
    per_op = {name: fingerprint_entry(ops[name]) for name in sorted(ops)}
    overall = hashlib.sha256(
        json.dumps({n: f["hash"] for n, f in per_op.items()}, sort_keys=True).encode()
    ).hexdigest()
    return {"overall_hash": overall, "op_count": len(per_op), "ops": per_op}


def _field_diff(a: dict, b: dict) -> list[str]:
    diffs = []
    for key in sorted(set(a) | set(b)):
        if key not in a:
            diffs.append(f"+field {key}")
        elif key not in b:
            diffs.append(f"-field {key}")
        elif a[key] != b[key]:
            if key == "__variants__":
                va, vb = a[key], b[key]
                for t in sorted(set(va) | set(vb)):
                    if t not in va:
                        diffs.append(f"  +variant {t}")
                    elif t not in vb:
                        diffs.append(f"  -variant {t}")
                    elif va[t] != vb[t]:
                        diffs.append(f"  ~variant {t}")
            else:
                diffs.append(f"~field {key}")
    return diffs


def compare(before: dict, after: dict) -> tuple[bool, list[str]]:
    msgs: list[str] = []
    bops, aops = before["ops"], after["ops"]
    for name in sorted(set(bops) | set(aops)):
        if name not in bops:
            msgs.append(f"+ op {name} (NEW)")
        elif name not in aops:
            msgs.append(f"- op {name} (REMOVED)")
        elif bops[name]["hash"] != aops[name]["hash"]:
            msgs.append(f"~ op {name}:")
            msgs.extend("    " + d for d in _field_diff(bops[name]["fields"], aops[name]["fields"]))
    return (before["overall_hash"] == after["overall_hash"]), msgs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--module", default="base", choices=sorted(_MODULES))
    p.add_argument("--save", metavar="FILE", help="write fingerprint snapshot here")
    p.add_argument("--compare", metavar="FILE", help="compare current registry vs snapshot")
    args = p.parse_args(argv)

    current = fingerprint(_load_ops(args.module))

    if args.save:
        Path(args.save).write_text(json.dumps(current, sort_keys=True) + "\n")
        print(f"saved {args.module} fingerprint: {current['op_count']} ops, "
              f"overall={current['overall_hash'][:16]} -> {args.save}")
        return 0

    if args.compare:
        before = json.loads(Path(args.compare).read_text())
        identical, msgs = compare(before, current)
        if identical:
            print(f"IDENTICAL: {args.module} behavior unchanged "
                  f"({current['op_count']} ops, {current['overall_hash'][:16]})")
            return 0
        print(f"CHANGED: {args.module} behavior differs from snapshot:")
        for m in msgs:
            print(m)
        return 1

    print(f"{args.module}: {current['op_count']} ops, overall={current['overall_hash'][:16]}")
    print("(use --save / --compare to check a refactor)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
