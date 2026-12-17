"""JavaScript's reading of JSON values, for the Python twins of web UI modules
(``provenance.py`` / ``webui/srcstack.js``, ``sass_tail.py`` / ``webui/sasstail.js``).

`||`, `??`, `== null`, String(x), Number(s), doubles past 2**53, arrays as keys and array
builtin properties all differ from Python, so these spell the JavaScript reading out; UNDEF is
`undefined`. Underscored names are package internals shared by the twins, compared with node
by tests/test_provenance_parity.py. Pure stdlib, no I/O.
"""
from __future__ import annotations

import math
import re

UNDEF = type("Undefined", (), {"__repr__": lambda self: "undefined"})()

_JS_WS = ("\t\n\x0b\x0c\r         "
          "         　﻿")
_WS = "[" + _JS_WS + "]"
_NO_KEY = object()
_SAFE = 2 ** 53
_NON_DECIMAL = re.compile(r"0[xX][0-9a-fA-F]+|0[oO][0-7]+|0[bB][01]+")
_INDEX = re.compile(r"0|[1-9][0-9]*")
#: non-index keys an array answers (length and inherited names, node 24's; the parity test checks)
_ARRAY_KEYS = frozenset((
    "length", "at", "concat", "constructor", "copyWithin", "entries",
    "every", "fill", "filter", "find", "findIndex", "findLast",
    "findLastIndex", "flat", "flatMap", "forEach", "includes", "indexOf",
    "join", "keys", "lastIndexOf", "map", "pop", "push", "reduce",
    "reduceRight", "reverse", "shift", "slice", "some", "sort", "splice",
    "toLocaleString", "toReversed", "toSorted", "toSpliced", "toString",
    "unshift", "values", "with", "__defineGetter__", "__defineSetter__",
    "__lookupGetter__", "__lookupSetter__", "__proto__", "hasOwnProperty",
    "isPrototypeOf", "propertyIsEnumerable", "valueOf"))
_BUILTIN = type("Builtin", (), {"__repr__": lambda self: "[builtin]"})()


def _jsnum(v):
    """A JSON number as JavaScript's double (integers past 2**53 round, past range Infinity)."""
    if type(v) is int and not -_SAFE <= v <= _SAFE:
        try:
            return float(v)
        except OverflowError:
            return math.inf if v > 0 else -math.inf
    return v


def _num_str(x: float) -> str:
    """``String(x)`` of a double: repr's shortest round-trip digits, plain from 1e-6 to below
    1e21, else with a signed exponent ("1e-7", "1.5e+21")."""
    if x != x:
        return "NaN"
    if x == 0:
        return "0"                                  # -0 too
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    mant, _, exp = repr(abs(x)).partition("e")
    whole, _, frac = mant.partition(".")
    digits = (whole + frac).lstrip("0")
    k = len(digits.rstrip("0"))
    n = len(digits) + (int(exp) if exp else 0) - len(frac)
    digits = digits[:k]
    if k <= n <= 21:
        out = digits + "0" * (n - k)
    elif 0 < n <= 21:
        out = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        out = "0." + "0" * -n + digits
    else:
        out = (digits[0] + ("." + digits[1:] if k > 1 else "") + "e"
               + ("+" if n >= 1 else "-") + str(abs(n - 1)))
    return ("-" if x < 0 else "") + out


def _get(obj, key):
    """``obj.key``: UNDEF when ``obj`` has no such field."""
    return obj.get(key, UNDEF) if isinstance(obj, dict) else UNDEF


def _nullish(v) -> bool:
    """``v == null``: null or undefined."""
    return v is None or v is UNDEF


def _truthy(v) -> bool:
    """JavaScript truthiness: false, 0, NaN, "", null, undefined falsy; arrays and objects truthy."""
    if _nullish(v) or v is False:
        return False
    if isinstance(v, bool):
        return True
    if isinstance(v, (int, float)):
        return v != 0 and not math.isnan(v)
    if isinstance(v, str):
        return v != ""
    return True


def _or(a, b):
    """``a || b``."""
    return a if _truthy(a) else b


def _js_str(v) -> str:
    """``String(v)`` for the values a key is spelled from."""
    if v is UNDEF:
        return "undefined"
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return _num_str(v)
    if isinstance(v, int):
        return str(v) if -_SAFE <= v <= _SAFE else _num_str(_jsnum(v))
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return ",".join("" if _nullish(x) else _js_str(x) for x in v)
    return "[object Object]"


def _num(v):
    """``v`` as a number-keyed Map key (a bool is not a number there)."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return _jsnum(v)
    return _NO_KEY


def _at(seq, i):
    """``seq[i]`` for an array or object: UNDEF when absent (no negative or fractional indexing)."""
    if isinstance(seq, dict):
        return seq.get(_js_str(i), UNDEF)
    if not isinstance(seq, (list, str)):
        return UNDEF
    if isinstance(i, bool) or not isinstance(i, (int, float)):
        # any other key is its string ("3" indexes, "03" does not; "length" and builtins answer)
        s = _js_str(i)
        if not _INDEX.fullmatch(s):
            if isinstance(seq, list) and s in _ARRAY_KEYS:
                return len(seq) if s == "length" else _BUILTIN
            return UNDEF
        i = int(s)
    elif isinstance(i, float):
        if not i.is_integer():
            return UNDEF
        i = int(i)
    if isinstance(seq, str):
        # strings index UTF-16 code units (half an astral character is a lone surrogate)
        u = seq.encode("utf-16-le", "surrogatepass")
        return (u[2 * i:2 * i + 2].decode("utf-16-le", "surrogatepass")
                if 0 <= i < len(u) // 2 else UNDEF)
    return seq[i] if 0 <= i < len(seq) else UNDEF


_DECIMAL = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _to_primitive(v):
    """ToPrimitive: an array is its joined string, an object "[object Object]"."""
    if isinstance(v, list):
        return _js_str(v)
    if isinstance(v, dict):
        return "[object Object]"
    return v


def _to_number(v):
    """``Number(v)``: null 0, booleans 0/1, undefined NaN; strings trimmed and read as decimal,
    0x/0o/0b or [+-]Infinity ("" is 0, else NaN); arrays and objects via their string."""
    v = _to_primitive(v)
    if v is None or v is False:
        return 0
    if v is True:
        return 1
    if isinstance(v, (int, float)):
        return _jsnum(v)
    if not isinstance(v, str):
        return math.nan
    s = _trim(v)
    if s == "":
        return 0
    if _DECIMAL.fullmatch(s):
        return float(s)
    if _NON_DECIMAL.fullmatch(s):
        return _jsnum(int(s, 0))
    if s in ("Infinity", "+Infinity"):
        return math.inf
    return -math.inf if s == "-Infinity" else math.nan


def _gt(a, b) -> bool:
    """``a > b``: strings by UTF-16 code units, else numerically (NaN false)."""
    a, b = _to_primitive(a), _to_primitive(b)
    if isinstance(a, str) and isinstance(b, str):
        return (a.encode("utf-16-be", "surrogatepass")
                > b.encode("utf-16-be", "surrogatepass"))
    return _to_number(a) > _to_number(b)


def _lt(a, b) -> bool:
    """``a < b`` (``b > a``: the same comparison, operands swapped)."""
    return _gt(b, a)


def _ge(a, b) -> bool:
    """``a >= b``: as :func:`_gt`, false when either side is NaN."""
    a, b = _to_primitive(a), _to_primitive(b)
    if isinstance(a, str) and isinstance(b, str):
        return (a.encode("utf-16-be", "surrogatepass")
                >= b.encode("utf-16-be", "surrogatepass"))
    return _to_number(a) >= _to_number(b)


def _strict_eq(a, b) -> bool:
    """``a === b``: null is not undefined, 1 is not true, objects by identity."""
    if _nullish(a) or _nullish(b) or isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return _jsnum(a) == _jsnum(b)
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    return a is b


def _trim(s) -> str:
    """``String.prototype.trim``."""
    return s.strip(_JS_WS)


def _digits(ds: str):
    """``+ds`` for ASCII digits as a double (Infinity past range, no huge int())."""
    ds = ds.lstrip("0") or "0"
    return math.inf if len(ds) > 309 else _jsnum(int(ds))


def _length(v):
    """``v.length``: an array's, a string's (UTF-16 units), an object's own field, else undefined."""
    if isinstance(v, list):
        return len(v)
    if isinstance(v, str):
        return len(v.encode("utf-16-le", "surrogatepass")) // 2
    return _get(v, "length")


def _plain(v):
    """A frame value as srcstack.js's JSON.stringify writes it: undefined and non-finite null."""
    t = type(v)
    if t is int:
        return v if -_SAFE <= v <= _SAFE else _plain(_jsnum(v))
    if t is float:
        return v if math.isfinite(v) else None
    return None if v is UNDEF else v
