"""one_off_run's JSON helpers: the per-item wire budget, the normalization of a result to what JSON
carries, the decoding of a batch, and the result that refuses a batch that is too long.

one_off_run hands each cap in from its own module's name (``limit``, ``max_items``), so a test that sets
that name there, as the tests of the caps do, is seen here."""
from __future__ import annotations

import json
import math
import re
import sys
from typing import Any

from ._run_buffers import _MAX_RUN_PAYLOAD_BYTES
from ._run_launch import _error_result


def _rejected_batch_too_long(count: int, *, max_items: int) -> dict[str, Any]:
    return {
        "kind": "run_cubin_result@1",
        "ok": False,
        "error": (
            f"run batch too long: {count} items "
            f"(max {max_items})"),
        "error_type": "ValueError",
        "outputs": [],
        "mode": "gpu_run_cubin_rejected",
    }


_NON_PRINT_ASCII_RE = re.compile(r"[\x00-\x07\x0b\x0e-\x1f\x7f]")
_JSON_ESC_SCAN_RE = re.compile(r'[\x00-\x1f"\\\x7f]|[^\x00-\x7f]')
_TWO_CHAR_ESCAPES = frozenset(('"', "\\", "\b", "\f", "\n", "\r", "\t"))
_CONTAINER_EXIT = object()
_EXACT_JSON_SCALARS = frozenset((str, int, float, bool, type(None)))
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _payload_too_large(cap: int) -> ValueError:
    return ValueError(f"run payload too large: > {cap} bytes (max {cap})")


def _json_str_len(s: str, remaining: int, cap: int) -> int:
    """Exact ``len(json.dumps(s, ensure_ascii=True))`` without materializing ASCII strings."""
    n = len(s)
    if n + 2 > remaining:
        raise _payload_too_large(cap)
    if s.isascii():
        if s.isprintable() and '"' not in s and "\\" not in s:
            return n + 2
        if _NON_PRINT_ASCII_RE.search(s) is None:
            out = n + 2 + (
                s.count('"') + s.count("\\") + s.count("\b")
                + s.count("\f") + s.count("\n") + s.count("\r") + s.count("\t")
            )
            if out > remaining:
                raise _payload_too_large(cap)
            return out
    out = n + 2
    for match in _JSON_ESC_SCAN_RE.finditer(s):
        ch = match.group(0)
        if ch in _TWO_CHAR_ESCAPES:
            out += 1
        elif ord(ch) <= 0xFFFF:
            out += 5
        else:
            out += 11
        if out > remaining:
            raise _payload_too_large(cap)
    return out


def _json_float_text(val: float) -> str:
    if math.isnan(val):
        return "NaN"
    if math.isinf(val):
        return "-Infinity" if val < 0 else "Infinity"
    return repr(val)


def _check_object_payload_size(obj, limit: int | None = None) -> None:
    """Enforce the per-item wire budget using exact JSON-serialized sizes without materializing large ASCII leaves.

    The size is json.dumps's with its default separators (", " and ": "), ``ensure_ascii=True``,
    and ``allow_nan=True`` — the exact bytes the JSON path measures."""
    cap = _MAX_RUN_PAYLOAD_BYTES if limit is None else int(limit)
    total = 0
    active: set[int] = set()
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if cur is _CONTAINER_EXIT:
            active.remove(stack.pop())
            continue
        ct = type(cur)
        if ct is str:
            total += _json_str_len(cur, cap - total, cap)
        elif cur is None:
            total += 4
        elif ct is bool:
            total += 4 if cur else 5
        elif ct is int:
            total += len(str(cur))
        elif ct is float:
            if math.isnan(cur):
                total += 3
            elif math.isinf(cur):
                total += 9 if cur < 0 else 8
            else:
                total += len(repr(cur))
        elif ct is dict:
            cid = id(cur)
            if cid in active:
                raise ValueError("Circular reference detected")
            active.add(cid)
            n = len(cur)
            total += 2 + (4 * n - 2 if n else 0)     # the braces, n ": " and n - 1 ", "
            if total > cap:
                raise _payload_too_large(cap)
            stack.append(cid)
            stack.append(_CONTAINER_EXIT)
            # Push in reverse iteration order so checks preserve dict key order.
            items = list(cur.items())
            for k, v in reversed(items):
                kt = type(k)
                if kt is str:
                    total += _json_str_len(k, cap - total, cap)
                elif k is None:
                    total += 6
                elif kt is bool:
                    total += 6 if k else 7
                elif kt is int:
                    total += len(str(k)) + 2
                elif kt is float:
                    total += len(_json_float_text(k)) + 2
                else:
                    # Reject invalid keys (e.g. tuple) and measure scalar subclasses identically to json.dumps.
                    total += len(json.dumps({k: 0})) - 5
                if total > cap:
                    raise _payload_too_large(cap)
                stack.append(v)
        elif ct is list or ct is tuple:
            cid = id(cur)
            if cid in active:
                raise ValueError("Circular reference detected")
            active.add(cid)
            n = len(cur)
            total += 2 + (2 * n - 2 if n else 0)     # the brackets and n - 1 ", "
            stack.append(cid)
            stack.append(_CONTAINER_EXIT)
            stack.extend(reversed(cur))
        elif not isinstance(cur, (dict, list, tuple, str, int, float, bool)):
            raise TypeError(f"Object of type {ct.__name__} is not JSON serializable")
        else:
            # Subclasses delegate to json.dumps so overrides (e.g. __len__/items) match.
            total += len(json.dumps(cur))
        if total > cap:
            raise _payload_too_large(cap)


def _normalize_json_key(key: Any) -> str:
    kt = type(key)
    if kt is str:
        return key
    if key is None:
        return "null"
    if kt is bool:
        return "true" if key else "false"
    if kt is int:
        return str(key)
    if kt is float:
        return _json_float_text(key)
    encoded = json.dumps({key: 0})
    return next(iter(json.loads(encoded)))


def _normalize_json_value(cur: Any, active: set[int]) -> Any:
    """Validate JSON serializability and normalize tuples/scalar keys without calling json.dumps on clean trees."""
    ct = type(cur)
    if ct in _EXACT_JSON_SCALARS:
        if ct is str:
            if not cur.isascii() and _SURROGATE_RE.search(cur) is not None:
                return json.loads(json.dumps(cur))
            return cur
        if ct is int:
            max_d = sys.get_int_max_str_digits()
            if max_d > 0 and cur.bit_length() > (max_d - 1) * 3:
                str(cur)  # Enforce sys.get_int_max_str_digits() (ValueError above active limit).
        return cur
    if ct is list:
        cid = id(cur)
        if cid in active:
            raise ValueError("Circular reference detected")
        active.add(cid)
        try:
            out: list[Any] | None = None
            for idx, elem in enumerate(cur):
                norm = _normalize_json_value(elem, active)
                if out is None:
                    if norm is not elem:
                        out = cur[:idx] + [norm]
                else:
                    out.append(norm)
            return cur if out is None else out
        finally:
            active.remove(cid)
    if ct is tuple:
        cid = id(cur)
        if cid in active:
            raise ValueError("Circular reference detected")
        active.add(cid)
        try:
            return [_normalize_json_value(elem, active) for elem in cur]
        finally:
            active.remove(cid)
    if ct is dict:
        cid = id(cur)
        if cid in active:
            raise ValueError("Circular reference detected")
        active.add(cid)
        try:
            out_dict: dict[str, Any] | None = None
            for idx, (k, v) in enumerate(cur.items()):
                nk = (_normalize_json_value(k, active) if type(k) is str
                      else _normalize_json_key(k))
                nv = _normalize_json_value(v, active)
                if out_dict is None:
                    if nk is not k or nv is not v:
                        out_dict = dict(list(cur.items())[:idx])
                        out_dict[nk] = nv
                else:
                    out_dict[nk] = nv
            return cur if out_dict is None else out_dict
        finally:
            active.remove(cid)
    if not isinstance(cur, (dict, list, tuple, str, int, float, bool)):
        raise TypeError(f"Object of type {ct.__name__} is not JSON serializable")
    return json.loads(json.dumps(cur))


def _ensure_json_result(result: dict[str, Any]) -> dict[str, Any]:
    """Ensure an isolated object result matches the JSON path's schema and error isolation."""
    try:
        return _normalize_json_value(result, set())
    except Exception as exc:
        return _error_result(exc)


def _encode_isolated_result(result: dict[str, Any]) -> str:
    """Encode an isolated result dict, folding JSON serialization failures into an error envelope."""
    try:
        return json.dumps(result)
    except Exception as exc:
        return json.dumps(_error_result(exc))


def _decode_json_batch(payloads_json: list, *, limit: int) -> tuple[list[Any], dict[int, BaseException]]:
    cap = int(limit)
    parsed = []
    decode_errs: dict[int, BaseException] = {}
    for i, p in enumerate(payloads_json):
        if isinstance(p, (str, bytes, bytearray)) and len(p) > cap:
            decode_errs[i] = ValueError(
                f"run payload too large: {len(p)} bytes "
                f"(max {cap})")
            parsed.append(None)
            continue
        try:
            parsed.append(json.loads(p))
        except Exception as exc:
            decode_errs[i] = exc
            parsed.append(None)
    return parsed, decode_errs
