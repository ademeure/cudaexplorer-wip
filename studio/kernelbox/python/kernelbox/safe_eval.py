"""Safe arithmetic for declarative launch plans: ``"(n + BLOCK - 1) // BLOCK"`` against named
variables. Only whitelisted AST nodes run: numeric literals, names, + - * / // % **, unary
minus, comparisons and boolean ops (0 or 1), min/max/abs/ceil_div/round_up, trusted tuple
indexing (``shapes[0][1]``), tuples and ternaries. No imports, attributes, general
subscripts, other calls or strings."""
from __future__ import annotations

import ast
import functools
import operator


_MAX_POW_EXPONENT = 64  # 2**999999999 would be a DoS

# The widest int + - * / // % ** take as an operand, and a power may produce. A power past it is
# refused: each exponent <= 64 still let ``((((2**64)**64)**64)**64)**64`` build a ~128 MB int in
# seconds. So is a wider operand: plan variables that each square the last (``b = a * a``,
# ``c = b * b``, ...) doubled an int's width per variable, and now one product is at most twice it.
# 4096 bits is far beyond any grid/block/smem value.
_MAX_INT_BITS = 4096


def _safe_pow(base, exp):
    if isinstance(exp, (int, float)) and abs(exp) > _MAX_POW_EXPONENT:
        raise SafeEvalError(
            f"Exponent too large: {exp} (max {_MAX_POW_EXPONENT})")
    # 0 ** -n: a plan-expression error, not a bare ZeroDivisionError.
    if (isinstance(base, (int, float)) and base == 0
            and isinstance(exp, (int, float)) and exp < 0):
        raise SafeEvalError(
            "Cannot raise 0 to a negative power — check the plan "
            f"expression: {base} ** {exp}")
    # Predict the bit length (base bits x exp) and refuse before the expensive pow.
    if (isinstance(base, int) and not isinstance(base, bool)
            and isinstance(exp, int) and not isinstance(exp, bool)
            and exp > 0):
        abs_base = abs(base)
        if abs_base >= 2:
            predicted_bits = abs_base.bit_length() * exp
            if predicted_bits > _MAX_INT_BITS:
                raise SafeEvalError(
                    f"Pow result too large: base={base}^exp={exp} "
                    f"would produce ~{predicted_bits}-bit int "
                    f"(max {_MAX_INT_BITS} bits)")
    result = operator.pow(base, exp)
    # Belt and braces for what the prediction misses.
    if isinstance(result, int) and not isinstance(result, bool):
        if result.bit_length() > _MAX_INT_BITS:
            raise SafeEvalError(
                f"Pow result too large: {result.bit_length()}-bit "
                f"int (max {_MAX_INT_BITS} bits)")
    return result


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _safe_pow,
}

_UNARY_OPS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_CMP_OPS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}

_BOOL_OPS = (ast.And, ast.Or)

_SAFE_FUNCS = {
    "min": min,
    "max": max,
    "abs": abs,
}


class SafeEvalError(ValueError):
    """Raised when an expression cannot be safely evaluated."""


def _ceil_div(x, y):
    if y == 0:
        raise SafeEvalError("Division by zero")
    return (x + y - 1) // y


def _round_up(x, y):
    if y == 0:
        raise SafeEvalError("Division by zero")
    return _ceil_div(x, y) * y


_SAFE_FUNCS.update({
    "ceil_div": _ceil_div,
    "round_up": _round_up,
})


# The same CPU-DoS class: 2048 chars is far past any sane grid expression (~400).
_MAX_SAFE_EVAL_EXPR_LEN = 2048

# Plan expressions re-evaluate per case and step, so the parse is cached.
_MAX_CACHED_EXPR_LEN = 512


def _parse_expr(expr: str) -> ast.expr:
    try:
        return ast.parse(expr.strip(), mode="eval").body
    except SyntaxError as exc:
        raise SafeEvalError(f"Invalid expression: {expr!r}") from exc


# lru_cache never caches exceptions; _eval_node only reads the tree, so sharing ASTs is safe.
_parse_expr_cached = functools.lru_cache(maxsize=256)(_parse_expr)


def safe_eval(expr: str, context: dict[str, int | float | tuple]) -> int | float | tuple:
    """Evaluate a simple arithmetic expression with named variables.

    >>> safe_eval("(n + BLOCK - 1) // BLOCK", {"n": 4096, "BLOCK": 256})
    16
    >>> safe_eval("min(rows, 1024)", {"rows": 2048})
    1024
    >>> safe_eval("(grid_x, grid_y)", {"grid_x": 16, "grid_y": 32})
    (16, 32)
    """
    # Before ast.parse.
    if len(expr) > _MAX_SAFE_EVAL_EXPR_LEN:
        raise SafeEvalError(
            f"Expression too long ({len(expr)} > "
            f"{_MAX_SAFE_EVAL_EXPR_LEN} chars): plan expressions "
            "are bounded to defend against CPU-DoS amplifiers "
            "across many-step plans.")
    if len(expr) <= _MAX_CACHED_EXPR_LEN:
        node = _parse_expr_cached(expr)
    else:
        node = _parse_expr(expr)
    return _eval_node(node, context)


def safe_eval_int(expr, context: dict[str, int | float | tuple]) -> int:
    """Evaluate to an int (an int passes through). Fractional floats are refused: ``grid="n /
    3"`` used to truncate silently; integer-valued floats convert."""
    if isinstance(expr, bool):
        # bool is an int: True/False must not become grid dims 1/0.
        raise SafeEvalError(f"Expected int expression, got bool {expr!r}")
    if isinstance(expr, int):
        return expr
    if isinstance(expr, float):
        if not expr.is_integer():
            raise SafeEvalError(
                f"Expected int, got fractional float {expr!r} — "
                "grid/block/smem dims must be whole numbers.")
        return int(expr)
    result = safe_eval(str(expr), context)
    if isinstance(result, tuple):
        raise SafeEvalError(
            f"Expected int, got tuple from: {expr!r}")
    if isinstance(result, float) and not result.is_integer():
        raise SafeEvalError(
            f"Expected int, got fractional {result!r} from expression "
            f"{expr!r} — grid/block/smem dims must be whole numbers.")
    return int(result)


def _arithmetic_operand(value):
    """``value``, when + - * / // % ** may take it. A tuple is refused (``(0,) * 10**9`` built a
    billion-element tuple), and so is an int wider than _MAX_INT_BITS."""
    if isinstance(value, tuple):
        raise SafeEvalError("Arithmetic on a tuple is not allowed")
    if isinstance(value, int) and value.bit_length() > _MAX_INT_BITS:
        raise SafeEvalError(
            f"Operand too wide: an int of {value.bit_length()} bits "
            f"(max {_MAX_INT_BITS} bits)")
    return value


def _eval_node(node, ctx):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise SafeEvalError(f"Unsupported literal: {node.value!r}")

    if isinstance(node, ast.Name):
        if node.id in ctx:
            value = ctx[node.id]
            if isinstance(value, tuple):
                raise SafeEvalError(
                    f"Trusted tuple '{node.id}' must be indexed with "
                    f"literal indices, e.g. {_tuple_index_example(node.id)}")
            return value
        if node.id in _SAFE_FUNCS:
            # Handled in ast.Call.
            raise SafeEvalError(
                f"Function '{node.id}' must be called, not used as value")
        raise SafeEvalError(
            f"Unknown variable: '{node.id}'. "
            f"Available: {', '.join(sorted(ctx))}")

    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise SafeEvalError(
                f"Unsupported operator: {type(node.op).__name__}")
        left = _arithmetic_operand(_eval_node(node.left, ctx))
        right = _arithmetic_operand(_eval_node(node.right, ctx))
        if isinstance(right, (int, float)) and right == 0 and op in (
                operator.truediv, operator.floordiv, operator.mod):
            raise SafeEvalError("Division by zero")
        try:
            return op(left, right)
        except (OverflowError, TypeError) as exc:      # an int too wide for a float, or a str's arithmetic
            raise SafeEvalError(f"Arithmetic failed: {exc}") from None

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            return int(not _eval_node(node.operand, ctx))
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise SafeEvalError(
                f"Unsupported unary operator: {type(node.op).__name__}")
        try:
            return op(_eval_node(node.operand, ctx))
        except TypeError as exc:                        # the sign of a tuple
            raise SafeEvalError(f"Arithmetic failed: {exc}") from None

    # 0/1 keeps expressions numeric for plan predicates.
    if isinstance(node, ast.BoolOp):
        if not isinstance(node.op, _BOOL_OPS):
            raise SafeEvalError(
                f"Unsupported boolean operator: {type(node.op).__name__}")
        if isinstance(node.op, ast.And):
            for value in node.values:
                if not _eval_node(value, ctx):
                    return 0
            return 1
        for value in node.values:
            if _eval_node(value, ctx):
                return 1
        return 0

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise SafeEvalError(
                "Only simple function calls allowed "
                "(arithmetic allowlist only)")
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise SafeEvalError(
                f"Unknown function: '{node.func.id}'. "
                f"Allowed: {', '.join(sorted(_SAFE_FUNCS))}")
        if node.keywords:
            raise SafeEvalError("Keyword arguments not allowed")
        args = [_eval_node(a, ctx) for a in node.args]
        try:
            return fn(*args)
        except TypeError as exc:
            raise SafeEvalError(
                f"Bad arguments for {node.func.id}(): {exc}") from exc

    # Trusted names only: no ``(1, 2)[0]`` or dynamic indices.
    if isinstance(node, ast.Subscript):
        return _eval_trusted_tuple_subscript(node, ctx)

    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(e, ctx) for e in node.elts)

    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise SafeEvalError("Only simple comparisons (a < b) supported")
        op = _CMP_OPS.get(type(node.ops[0]))
        if op is None:
            raise SafeEvalError(
                f"Unsupported comparison: {type(node.ops[0]).__name__}")
        return int(op(_eval_node(node.left, ctx),
                       _eval_node(node.comparators[0], ctx)))

    if isinstance(node, ast.IfExp):
        cond = _eval_node(node.test, ctx)
        if cond:
            return _eval_node(node.body, ctx)
        return _eval_node(node.orelse, ctx)

    raise SafeEvalError(
        f"Unsupported expression node: {type(node).__name__}. "
        "Only arithmetic, allowlisted functions, trusted tuple indexing, "
        "tuples, and ternary allowed.")


def _tuple_index_example(name: str) -> str:
    if name == "shapes":
        return "shapes[0][0]"
    if name == "elements":
        return "elements[0]"
    return f"{name}[0]"


def _literal_index(node) -> int:
    if not (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        raise SafeEvalError(
            "Trusted tuple indices must be non-negative integer literals")
    index = int(node.value)
    if index < 0:
        raise SafeEvalError(
            "Trusted tuple indices must be non-negative integer literals")
    return index


def _eval_trusted_tuple_subscript(node, ctx):
    if isinstance(node.value, ast.Name):
        name = node.value.id
        if name not in {"shapes", "elements"}:
            raise SafeEvalError(
                "Only trusted tuple indexing is allowed, e.g. "
                "shapes[0][0] or elements[0]")
        if name not in ctx:
            raise SafeEvalError(f"Unknown variable: '{name}'")
        value = ctx[name]
        label = name
    elif isinstance(node.value, ast.Subscript):
        value = _eval_trusted_tuple_subscript(node.value, ctx)
        label = ast.unparse(node.value)
    else:
        raise SafeEvalError(
            "Only trusted tuple indexing is allowed, e.g. "
            "shapes[0][0] or elements[0]")
    if not isinstance(value, tuple):
        raise SafeEvalError(f"{label} is not a trusted tuple")
    index = _literal_index(node.slice)
    try:
        return value[index]
    except IndexError as exc:
        raise SafeEvalError(
            f"Trusted tuple index out of range: {label}[{index}]") from exc
