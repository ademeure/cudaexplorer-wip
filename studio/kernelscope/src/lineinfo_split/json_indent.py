"""JSON writing: the string tokens every artifact gives a non-finite float (``json_sanitize``,
``dump_json``), and ``json.dump(obj, fp, indent=N)``, byte for byte, at the C encoder's speed for
flat containers.

The stdlib runs its C encoder only without ``indent``; the pure-Python one took 1.35-1.8 s and
5.3 M writes for the 47 MB ktime document of a 16k-warp capture. Here a list, tuple or str-keyed
dict (not a subclass) holding only str, int, float, bool or None goes through the C encoder in
one call (its item separator carries the newline and indent), and only the containers above
those are walked in Python, with the stdlib encoder's own rules (json/encoder.py
``_make_iterencode``): the same text, the same TypeError for an unserializable value and the
same ValueError for a cycle.
"""
from __future__ import annotations

import json
import math
from json.encoder import INFINITY, encode_basestring_ascii


# JSON emission: a browser's JSON.parse rejects the bare NaN/Infinity Python emits, so every
# non-finite float serializes as an agreed string token. Write every artifact via dump_json.
def json_sanitize(obj):
    """Deep-copy ``obj`` with every non-finite float replaced by its string token ("NaN",
    "Infinity", "-Infinity"), so the result is strict JSON."""
    if isinstance(obj, float):
        if obj != obj:
            return "NaN"
        if obj == float("inf"):
            return "Infinity"
        if obj == float("-inf"):
            return "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {k: json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        # a read-back row: a flat list of plain floats and ints whose sum is finite holds no
        # non-finite float (NaN or an infinity makes the sum non-finite, and so may an overflow,
        # which takes the walk below), so its copy is the answer at C speed (65,536 values in
        # about 1 ms against 45 ms)
        # an exact list or tuple only: a subclass may iterate differently each time
        # The copy is taken first and checked, so a thread changing the list meanwhile
        # cannot slip a value past the check.
        if type(obj) in (list, tuple) and obj:
            copy = list(obj)
            if set(map(type, copy)) <= _NUMBERS:
                try:
                    if math.isfinite(sum(copy)):
                        return copy
                except OverflowError:   # an int past a float's range
                    pass
        return [json_sanitize(v) for v in obj]
    return obj


_NUMBERS = frozenset({float, int})


def dump_json(obj, fp, **kwargs):
    """json.dump under the non-finite-float string contract; use it at every dump site."""
    json.dump(json_sanitize(obj), fp, **kwargs)


_FLAT = frozenset({str, int, float, bool, type(None)})
_CONTAINERS = frozenset({list, tuple, dict})


def _float(o: float) -> str:
    if o != o:
        return "NaN"
    if o == INFINITY:
        return "Infinity"
    if o == -INFINITY:
        return "-Infinity"
    return float.__repr__(o)


def _scalar(o):
    """The stdlib's text for a scalar (subclasses as their base type), else None."""
    if isinstance(o, str):
        return encode_basestring_ascii(o)
    if o is None:
        return "null"
    if o is True:
        return "true"
    if o is False:
        return "false"
    if isinstance(o, int):
        return int.__repr__(o)
    if isinstance(o, float):
        return _float(o)
    return None


def _key(k) -> str:
    if isinstance(k, str):
        return k
    if isinstance(k, float):
        return _float(k)
    if k is True or k is False or k is None:
        return _scalar(k)
    if isinstance(k, int):
        return int.__repr__(k)
    raise TypeError(f"keys must be str, int, float, bool or None, not {k.__class__.__name__}")


def dumps(obj, indent: int = 1) -> str:
    """``json.dumps(obj, indent=indent)``."""
    out: list = []
    flat: dict = {}         # depth -> the C encoder whose item separator indents that depth
    markers: dict = {}
    pad = " " * indent

    def walk(o, depth: int) -> None:
        text = _scalar(o)
        if text is not None:
            out.append(text)
            return
        is_dict = isinstance(o, dict)
        if not (is_dict or isinstance(o, (list, tuple))):
            json.JSONEncoder().default(o)          # raises the stdlib's TypeError
        if not o:
            out.append("{}" if is_dict else "[]")
            return
        inner = "\n" + pad * (depth + 1)
        # an exact container only: a subclass is walked, iterated once as the stdlib does
        if (type(o) in _CONTAINERS and set(map(type, o.values() if is_dict else o)) <= _FLAT
                and (not is_dict or all(type(k) is str for k in o))):
            enc = flat.get(depth)
            if enc is None:
                enc = flat[depth] = json.JSONEncoder(separators=("," + inner, ": "))
            s = enc.encode(o)
            out.append(s[0] + inner + s[1:-1] + "\n" + pad * depth + s[-1])
            return
        if id(o) in markers:
            raise ValueError("Circular reference detected")
        markers[id(o)] = o
        sep = "," + inner
        out.append("{" + inner if is_dict else "[" + inner)
        first = True
        for item in (o.items() if is_dict else o):
            if not first:
                out.append(sep)
            first = False
            if is_dict:
                k, item = item
                out.append(encode_basestring_ascii(_key(k)) + ": ")
            walk(item, depth + 1)
        out.append("\n" + pad * depth + ("}" if is_dict else "]"))
        del markers[id(o)]

    walk(obj, 0)
    return "".join(out)


def dump(obj, fp, indent: int = 1) -> None:
    """``json.dump(obj, fp, indent=indent)``: one write of the whole text."""
    fp.write(dumps(obj, indent))
