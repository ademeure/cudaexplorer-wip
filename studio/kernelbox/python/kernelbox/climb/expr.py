"""Arithmetic over a shape's integer params for ``kbox climb`` task files (``"cdiv(T * D,
256)"``, ``"(T, 1, 1)"``), parsed by Python and evaluated over a closed node set:
numbers, params, ``+ - * / // % **``, unary minus, tuples, lists and :data:`FUNCS`.
Anything else refuses with the reason."""
from __future__ import annotations

import ast
import math
import operator

FUNCS = {
    "cdiv": lambda a, b: -(-a // b),
    "min": min, "max": max, "abs": abs,
    "ceil": math.ceil, "floor": math.floor, "int": int,
    "log2": math.log2, "sqrt": math.sqrt,
}

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow}


class ExprError(ValueError):
    """An expression that cannot be evaluated, with the reason."""


def evaluate(expr, params: dict):
    """``expr`` (a number, string, list or tuple) with ``params`` bound; a whole float stays a
    float (see :func:`as_int`)."""
    if isinstance(expr, bool):
        raise ExprError(f"{expr!r}: a boolean is not a number")
    if isinstance(expr, (int, float)):
        return expr
    if isinstance(expr, (list, tuple)):
        return [evaluate(e, params) for e in expr]
    if not isinstance(expr, str):
        raise ExprError(f"{expr!r}: expected a number or an expression string")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise ExprError(f"{expr!r}: not an expression ({e.msg})") from None
    return _eval(tree.body, params, expr)


def _eval(node, params, src):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in params:
            return params[node.id]
        raise ExprError(f"{src!r}: {node.id!r} is not a param of this shape "
                        f"(params: {', '.join(sorted(params)) or 'none'})")
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = _eval(node.left, params, src), _eval(node.right, params, src)
        try:
            return _BIN[type(node.op)](a, b)
        except (ZeroDivisionError, OverflowError) as e:
            raise ExprError(f"{src!r}: {e}") from None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand, params, src)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_eval(e, params, src) for e in node.elts]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in FUNCS and not node.keywords:
        args = [_eval(a, params, src) for a in node.args]
        try:
            return FUNCS[node.func.id](*args)
        except (TypeError, ValueError, ZeroDivisionError) as e:
            raise ExprError(f"{src!r}: {node.func.id}(): {e}") from None
    raise ExprError(f"{src!r}: {ast.dump(node)[:60]} is not allowed (numbers, "
                    f"params, + - * / // % **, and {', '.join(sorted(FUNCS))})")


def as_int(value, what: str) -> int:
    """``value`` as an int: an int, or a float that is a whole number."""
    if isinstance(value, bool):
        raise ExprError(f"{what}: a boolean is not an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ExprError(f"{what}: {value!r} is not an integer")


def dims(value, params: dict, what: str) -> list:
    """A grid or block (an int, or 1-3 ints) as three positive ints."""
    v = evaluate(value, params)
    v = v if isinstance(v, list) else [v]
    if not 1 <= len(v) <= 3:
        raise ExprError(f"{what}: {value!r} gives {len(v)} dims; 1-3 expected")
    out = [as_int(x, what) for x in v]
    if any(x < 1 for x in out):
        raise ExprError(f"{what}: {value!r} = {out}; every dim must be >= 1")
    return out + [1] * (3 - len(out))
