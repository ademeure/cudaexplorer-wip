"""Raw (un-flattened) aten calls from the registry, for dependency probing.

The registry's lambdas flatten their results to match flat kernel buffers, which destroys shapes
(mm's (64, 48) becomes (3072,), sort loses its indices). This parses ``registry.py``, finds the
innermost ``torch.ops.aten.X.Y(...)`` or ``torch.X(...)`` call of each entry's lambda
(unwrapping ``.flatten()`` and ``[0]``) and compiles it. Closures, dynamic getattr, several aten
calls or unreadable tuple indexing fall back to ``op['aten']``."""
from __future__ import annotations

import ast
import os
import sys
from types import SimpleNamespace


# Same gate as probe.py's, so the depmap sweep stays quiet.
_RAW_ATEN_DEBUG = os.environ.get("KBOX_PROBE_DEBUG", "") not in ("", "0")


def _log_raw_aten_failure(where, exc):
    """Log a swallowed exception under ``[probe]`` when KBOX_PROBE_DEBUG is set."""
    if not _RAW_ATEN_DEBUG:
        return
    print(f"[probe] raw_aten.{where} swallowed {type(exc).__name__}: {exc}",
          file=sys.stderr, flush=True)


def _get_attr_path(node):
    """torch.ops.aten.mm.default -> ['torch', 'ops', 'aten', 'mm', 'default']"""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        sub = _get_attr_path(node.value)
        if sub is None:
            return None
        return sub + [node.attr]
    return None


def _find_aten_call(body_node):
    """The core torch call of an expression: one ``torch.ops.aten.X.Y``,
    ``torch.nn.functional.X`` or ``torch.X`` call, in that order of preference, else None.
    Several independent torch calls are refused: picking one would misdescribe the op, and the
    caller falls back to the wrapped lambda with a caveat banner."""
    aten_calls = []
    nn_func_calls = []
    torch_calls = []
    all_top_torch_calls = []
    for n in ast.walk(body_node):
        if isinstance(n, ast.Call):
            path = _get_attr_path(n.func)
            if path is None or path[0] != "torch":
                continue
            all_top_torch_calls.append(n)
            if len(path) >= 4 and path[1] == "ops" and path[2] == "aten":
                aten_calls.append((n, len(path)))
            elif (len(path) >= 4 and path[1] == "nn"
                  and path[2] == "functional"):
                nn_func_calls.append(n)
            elif len(path) == 2 and path[1] != "ops":
                torch_calls.append(n)

    # A call under another torch call (``.flatten()`` on an aten call) is a wrapper, not counted.
    def _is_nested(call_node, all_calls):
        for other in all_calls:
            if other is call_node:
                continue
            for child in ast.walk(other):
                if child is call_node:
                    return True
        return False

    independent_calls = [
        c for c in all_top_torch_calls if not _is_nested(c, all_top_torch_calls)
    ]
    if len(independent_calls) > 1:
        # Composite (torch.stack of two rfft parts): refuse.
        return None

    if aten_calls:
        aten_calls.sort(key=lambda x: x[1], reverse=True)
        return aten_calls[0][0]
    if nn_func_calls:
        return nn_func_calls[0]
    if torch_calls:
        return torch_calls[0]
    return None


def _fallback_list_element(lambda_node):
    """The first element of the lambda body's list, for an expression with no torch call
    (``[inp[0] * inp[1] * 2.0]``): it keeps the inputs' shape."""
    body = lambda_node.body
    if isinstance(body, ast.List) and body.elts:
        return body.elts[0]
    return body


def _normalize_fixture_text(call_node):
    """Unparse an AST Call node to source text for the fixture line."""
    # ast.unparse raises ValueError or AttributeError on odd nodes; anything else is a bug.
    try:
        text = ast.unparse(call_node)
    except (ValueError, AttributeError, TypeError) as exc:
        _log_raw_aten_failure("_normalize_fixture_text", exc)
        return None
    # Keep literal: renaming inp[0] to self would mislead.
    return text


class RawAtenResolver:
    """op_name -> (compiled call, fixture text), parsed from registry.py once; ``call()``
    evaluates with ``inp=inputs``."""

    def __init__(self, registry_path=None):
        if registry_path is None:
            # Locate the registry sources through its package.
            from pathlib import Path
            from .ref_kernels import registry as _registry_mod
            reg_dir = Path(_registry_mod.__file__).resolve().parent
            names = getattr(_registry_mod, "REGISTRY_SOURCE_NAMES", ())
            source_paths = [str(reg_dir / name) for name in names] or [_registry_mod.__file__]
        else:
            source_paths = [registry_path]

        trees = []
        for path in source_paths:
            with open(path) as f:
                src = f.read()
            try:
                trees.append(ast.parse(src))
            except SyntaxError as e:
                raise RuntimeError(
                    f"Failed to parse {path}: {e}") from e

        combined = ast.Module(
            body=[stmt for parsed in trees for stmt in parsed.body],
            type_ignores=[],
        )
        self.entries = {}
        self._build(combined)

    def _build(self, tree):
        """Extract each registration's lambda core. Four patterns, walked in order with later
        ones overwriting, matching ``OPS[name]``'s last-call-wins: bulk ``(name, lambda)`` tuple
        lists in a ``_reg`` loop, direct ``_reg(..., aten=lambda)``, dict-of-specs loops (the
        most specific), and the declarative ``op("name", expected=lambda t, d: ...)``."""
        # Pattern 1: only tuples in a for-loop whose body calls ``_reg``, so unrelated ``(str,
        # lambda)`` pairs are not registered.
        for node in ast.walk(tree):
            if not isinstance(node, ast.For):
                continue
            uses_reg = False
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == "_reg"):
                    uses_reg = True
                    break
            if not uses_reg:
                continue
            # The iterator must be a literal list of (str, lambda) pairs.
            it = node.iter
            if not isinstance(it, (ast.List, ast.Tuple)):
                continue
            for entry in it.elts:
                if not isinstance(entry, ast.Tuple) or len(entry.elts) != 2:
                    continue
                name_node, lam_node = entry.elts
                if not (isinstance(name_node, ast.Constant)
                        and isinstance(name_node.value, str)
                        and isinstance(lam_node, ast.Lambda)):
                    continue
                self._register_from_lambda(name_node.value, lam_node)

        # Pattern 2: direct _reg calls with aten=lambda.
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Name) or node.func.id != "_reg":
                continue
            if not node.args:
                continue
            name_node = node.args[0]
            if not (isinstance(name_node, ast.Constant)
                    and isinstance(name_node.value, str)):
                continue
            name = name_node.value

            for kw in node.keywords:
                if kw.arg == "aten" and isinstance(kw.value, ast.Lambda):
                    self._register_from_lambda(name, kw.value)
                    break

        # Pattern 3: dict-of-specs.
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            for key, val in zip(node.keys, node.values):
                if not (isinstance(key, ast.Constant)
                        and isinstance(key.value, str)
                        and isinstance(val, ast.Dict)):
                    continue
                name = key.value
                for inner_k, inner_v in zip(val.keys, val.values):
                    if (isinstance(inner_k, ast.Constant)
                            and inner_k.value == "aten"
                            and isinstance(inner_v, ast.Lambda)):
                        self._register_from_lambda(name, inner_v)
                        break

        # Pattern 4: the declarative op("name", expected=...) DSL.
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Name) or node.func.id != "op":
                continue
            if not node.args:
                continue
            name_node = node.args[0]
            if not (isinstance(name_node, ast.Constant)
                    and isinstance(name_node.value, str)):
                continue
            name = name_node.value
            for kw in node.keywords:
                if kw.arg == "expected" and isinstance(kw.value, ast.Lambda):
                    self._register_from_lambda(name, kw.value)
                    break

    def _register_from_lambda(self, name, lambda_node):
        call_node = _find_aten_call(lambda_node.body)
        if call_node is None:
            # The whole list-wrapped body, for pure arithmetic lambdas (native_dropout).
            call_node = _fallback_list_element(lambda_node)
            if call_node is None:
                return
        # compile raises SyntaxError, ValueError or TypeError on bad nodes; anything else is a bug.
        try:
            expr = ast.Expression(body=call_node)
            ast.fix_missing_locations(expr)
            code = compile(expr, f"<raw_aten:{name}>", "eval")
        except (SyntaxError, ValueError, TypeError) as exc:
            _log_raw_aten_failure(f"_register_from_lambda[{name}]", exc)
            return
        fixture = _normalize_fixture_text(call_node)
        # Does the expression read the dims dict ``d``? ``dims_from_inputs`` int()s
        # every dim, which under make_fx specializes every shape symbol and makes
        # symbolic cross-validation vacuous.
        needs_dims = any(
            isinstance(n, ast.Name) and n.id == "d"
            for n in ast.walk(call_node)
        )
        self.entries[name] = {
            "code": code, "fixture": fixture, "needs_dims": needs_dims,
        }

    def has(self, name):
        return name in self.entries

    def fixture(self, name):
        e = self.entries.get(name)
        return e["fixture"] if e else None

    def call(self, name, inputs):
        """Evaluate the compiled call with ``inp=inputs`` -> (result, fixture_text). torch, CUDA
        and numpy RNGs are seeded first, so fixtures that allocate random tensors
        (convolution_backward's ``torch.randn``) give the same output on every probe."""
        import torch
        import numpy as np
        entry = self.entries[name]
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        np.random.seed(0)
        namespace = {
            "torch": torch,
            "np": np,
            "inp": inputs,
            "d": {},
            "t": SimpleNamespace(),
        }
        try:
            from kernelbox.ref_kernels.registry import OPS
            from kernelbox.ref_kernels.registry_dsl import (
                TensorArgs,
                dims_from_inputs,
            )

            op_entry = OPS.get(name)
            if op_entry is not None:
                # Concrete dims only when the fixture reads ``d`` (see needs_dims).
                if entry.get("needs_dims", True):
                    context_exprs = {
                        **dict(op_entry.get("params") or {}),
                        **dict(op_entry.get("derived") or {}),
                    }
                    current_dims = dims_from_inputs(
                        tuple(op_entry.get("tensors") or ()),
                        list(inputs),
                        dict(op_entry.get("dims") or {}),
                        context_exprs,
                    )
                    namespace["d"] = current_dims
                namespace["t"] = TensorArgs(
                    tuple(op_entry.get("tensor_names") or ()),
                    list(inputs),
                )
        except (ImportError, KeyError, TypeError, ValueError) as exc:
            _log_raw_aten_failure(f"call[{name}]", exc)

        result = eval(entry["code"], namespace)
        return result, entry["fixture"]
